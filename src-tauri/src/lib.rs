// Attribution: Keyring credential storage pattern adapted from
// justQrius/live_interview_agent (MIT, commit 772ba4e, Copyright (c) 2026 Live Interview Agent).
// Sidecar management redesigned for automated ephemeral port + 256-bit bearer token auth.
//
// Local Process Security Model & Limitations:
// - The 256-bit ephemeral `P00_SIDECAR_TOKEN` is generated per launch and passed to the Python
//   sidecar strictly via environment variable (`.env`), never via CLI arguments (which are visible
//   in Task Manager / process listings) and never written to stdout/stderr logs.
// - The sidecar binds strictly to `127.0.0.1` and validates both the bearer token and `Origin`.
// - Limitation: On desktop OSes (including Windows), same-user or elevated local processes can
//   inspect process environment blocks or loopback traffic; this architecture protects against
//   remote/LAN access and untrusted browser/webview origins, not compromised same-user malware.
// - Raw API keys stored in Windows Credential Manager are NEVER exposed to the frontend JS layer:
//   `retrieve_api_key_internal` is Rust-only and `list_configured_providers` returns masked hints.

use keyring::Entry;
use rand::RngCore;
use serde::Serialize;
use std::collections::HashMap;
use std::io::{Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::sync::Mutex;
use std::time::Duration;
use tauri::{Manager, RunEvent, State};

const KEYRING_SERVICE: &str = "com.p00.ai-interview-copilot";
const KNOWN_PROVIDERS: &[&str] = &["deepgram", "assemblyai", "groq", "cerebras", "gemini", "openai", "anthropic"];

pub struct SidecarState {
    pub port: u16,
    pub token: String,
    pub child: Mutex<Option<Child>>,
    pub startup_error: Option<String>,
}

#[derive(Serialize)]
pub struct SidecarInfo {
    pub port: u16,
    pub token: String,
    pub running: bool,
    pub error: Option<String>,
}

#[derive(Serialize, Clone, Debug, PartialEq, Eq)]
pub struct ProviderStatus {
    pub provider: String,
    pub configured: bool,
    pub masked_hint: String,
}

#[derive(Serialize, Clone, Debug, PartialEq, Eq)]
pub struct SyncCredentialsResult {
    pub synced_providers: Vec<String>,
}

fn generate_ephemeral_token() -> String {
    let mut bytes = [0u8; 32];
    rand::thread_rng().fill_bytes(&mut bytes);
    bytes.iter().map(|b| format!("{:02x}", b)).collect()
}

fn find_free_port() -> Result<u16, String> {
    let listener = TcpListener::bind("127.0.0.1:0").map_err(|e| e.to_string())?;
    let port = listener.local_addr().map_err(|e| e.to_string())?.port();
    Ok(port)
}

fn resolve_sidecar_paths() -> (PathBuf, PathBuf) {
    let sidecar_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .map(|p| p.join("sidecar"))
        .unwrap_or_else(|| PathBuf::from("sidecar"));
    let venv_python = sidecar_dir.join(".venv").join("Scripts").join("python.exe");
    let python_exe = if venv_python.exists() {
        venv_python
    } else {
        PathBuf::from("python")
    };
    (sidecar_dir, python_exe)
}

fn spawn_sidecar(port: u16, token: &str) -> Result<Child, String> {
    let (sidecar_dir, python_exe) = resolve_sidecar_paths();
    let mut cmd = Command::new(&python_exe);
    // Security: P00_SIDECAR_TOKEN is passed exclusively via environment variable, never CLI args.
    cmd.current_dir(&sidecar_dir)
        .args(["-m", "app.main", "--host", "127.0.0.1", "--port", &port.to_string()])
        .env("P00_SIDECAR_TOKEN", token)
        .env("PYTHONUNBUFFERED", "1")
        .stdout(Stdio::inherit())
        .stderr(Stdio::inherit());
    cmd.spawn()
        .map_err(|e| format!("Failed to spawn Python sidecar ({}): {}", python_exe.display(), e))
}

fn start_sidecar_with_retries(token: &str, max_attempts: usize) -> (u16, Option<Child>, Option<String>) {
    let mut last_port = 8765;
    let mut last_error: Option<String> = None;

    for _attempt in 0..max_attempts.max(1) {
        let port = match find_free_port() {
            Ok(p) => p,
            Err(e) => {
                last_error = Some(format!("Failed to allocate ephemeral loopback port: {}", e));
                continue;
            }
        };
        last_port = port;

        match spawn_sidecar(port, token) {
            Ok(mut child) => {
                // Brief check to catch immediate bind/port-conflict or import exits.
                std::thread::sleep(Duration::from_millis(150));
                match child.try_wait() {
                    Ok(None) => return (port, Some(child), None),
                    Ok(Some(status)) => {
                        last_error = Some(format!(
                            "Sidecar exited immediately on port {} with status {}",
                            port, status
                        ));
                    }
                    Err(e) => {
                        let _ = child.kill();
                        last_error = Some(format!("Failed to inspect sidecar process: {}", e));
                    }
                }
            }
            Err(e) => {
                last_error = Some(e);
            }
        }
    }

    (last_port, None, last_error)
}

#[tauri::command]
fn get_sidecar_info(state: State<SidecarState>) -> SidecarInfo {
    let running = state
        .child
        .lock()
        .map(|mut guard| match guard.as_mut() {
            Some(child) => matches!(child.try_wait(), Ok(None)),
            None => false,
        })
        .unwrap_or(false);
    SidecarInfo {
        port: state.port,
        token: state.token.clone(),
        running,
        error: if running { None } else { state.startup_error.clone() },
    }
}

#[tauri::command]
fn store_api_key(provider: String, api_key: String) -> Result<(), String> {
    if !KNOWN_PROVIDERS.contains(&provider.as_str()) {
        return Err(format!("Unsupported provider: {}", provider));
    }
    let trimmed = api_key.trim();
    if trimmed.is_empty() {
        return Err("API key cannot be empty".to_string());
    }
    let entry = Entry::new(KEYRING_SERVICE, &provider).map_err(|e| e.to_string())?;
    entry.set_password(trimmed).map_err(|e| e.to_string())
}

/// Rust-only helper to retrieve a stored API key from Windows Credential Manager.
/// Never exposed as a Tauri IPC command so untrusted frontend JS cannot read raw secrets.
fn retrieve_api_key_internal(provider: &str) -> Result<Option<String>, String> {
    if !KNOWN_PROVIDERS.contains(&provider) {
        return Err(format!("Unsupported provider: {}", provider));
    }
    let entry = Entry::new(KEYRING_SERVICE, provider).map_err(|e| e.to_string())?;
    match entry.get_password() {
        Ok(pw) => Ok(Some(pw)),
        Err(keyring::Error::NoEntry) => Ok(None),
        Err(e) => Err(e.to_string()),
    }
}

fn mask_secret(secret: &str) -> String {
    let chars: Vec<char> = secret.chars().collect();
    if chars.len() > 4 {
        let suffix: String = chars[chars.len() - 4..].iter().collect();
        format!("••••{}", suffix)
    } else {
        "configured".to_string()
    }
}

#[tauri::command]
fn delete_api_key(provider: String) -> Result<(), String> {
    if !KNOWN_PROVIDERS.contains(&provider.as_str()) {
        return Err(format!("Unsupported provider: {}", provider));
    }
    let entry = Entry::new(KEYRING_SERVICE, &provider).map_err(|e| e.to_string())?;
    match entry.delete_credential() {
        Ok(()) | Err(keyring::Error::NoEntry) => Ok(()),
        Err(e) => Err(e.to_string()),
    }
}

#[tauri::command]
fn list_configured_providers() -> Vec<ProviderStatus> {
    KNOWN_PROVIDERS
        .iter()
        .filter_map(|&p| match retrieve_api_key_internal(p) {
            Ok(Some(secret)) => Some(ProviderStatus {
                provider: p.to_string(),
                configured: true,
                masked_hint: mask_secret(&secret),
            }),
            _ => None,
        })
        .collect()
}

/// Posts in-memory credentials directly to the local sidecar over 127.0.0.1 using
/// std::net::TcpStream and the ephemeral bearer token, keeping raw secrets out of JS.
fn post_credentials_to_loopback(
    port: u16,
    token: &str,
    credentials: &HashMap<String, String>,
) -> Result<(), String> {
    let addr = SocketAddr::from(([127, 0, 0, 1], port));
    let mut stream = TcpStream::connect_timeout(&addr, Duration::from_secs(3))
        .map_err(|e| format!("Failed to connect to sidecar on 127.0.0.1:{}: {}", port, e))?;
    let _ = stream.set_read_timeout(Some(Duration::from_secs(5)));
    let _ = stream.set_write_timeout(Some(Duration::from_secs(5)));

    let body = serde_json::json!({ "credentials": credentials }).to_string();
    let request = format!(
        "POST /internal/credentials HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nAuthorization: Bearer {}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
        port,
        token,
        body.len(),
        body
    );

    stream
        .write_all(request.as_bytes())
        .map_err(|e| format!("Failed to send credentials to sidecar: {}", e))?;
    stream
        .flush()
        .map_err(|e| format!("Failed to flush credentials request: {}", e))?;

    let mut response = String::new();
    stream
        .read_to_string(&mut response)
        .map_err(|e| format!("Failed to read sidecar credential response: {}", e))?;

    let status_line = response.lines().next().unwrap_or("");
    if status_line.starts_with("HTTP/1.1 2") || status_line.starts_with("HTTP/1.0 2") {
        Ok(())
    } else {
        Err(format!(
            "Sidecar rejected credential sync with status: {}",
            status_line
        ))
    }
}

#[tauri::command]
fn sync_credentials_to_sidecar(state: State<SidecarState>) -> Result<SyncCredentialsResult, String> {
    let mut credentials: HashMap<String, String> = HashMap::new();
    let mut synced_providers: Vec<String> = Vec::new();

    for &provider in KNOWN_PROVIDERS {
        if let Ok(Some(secret)) = retrieve_api_key_internal(provider) {
            let trimmed = secret.trim().to_string();
            if !trimmed.is_empty() {
                credentials.insert(provider.to_string(), trimmed);
                synced_providers.push(provider.to_string());
            }
        }
    }

    post_credentials_to_loopback(state.port, &state.token, &credentials)?;
    Ok(SyncCredentialsResult { synced_providers })
}

pub fn run() {
    let token = generate_ephemeral_token();
    let (port, child, startup_error) = start_sidecar_with_retries(&token, 3);
    if let Some(ref err) = startup_error {
        eprintln!("[sidecar] startup failed on 127.0.0.1:{}: {}", port, err);
    }

    let app = tauri::Builder::default()
        .manage(SidecarState {
            port,
            token,
            child: Mutex::new(child),
            startup_error,
        })
        .invoke_handler(tauri::generate_handler![
            get_sidecar_info,
            store_api_key,
            delete_api_key,
            list_configured_providers,
            sync_credentials_to_sidecar,
        ])
        .build(tauri::generate_context!())
        .expect("error while building tauri application");

    app.run(|app_handle, event| {
        if let RunEvent::Exit = event {
            if let Some(state) = app_handle.try_state::<SidecarState>() {
                if let Ok(mut guard) = state.child.lock() {
                    if let Some(mut child) = guard.take() {
                        let _ = child.kill();
                        let _ = child.wait();
                    }
                }
            }
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_mask_secret_hides_prefix() {
        assert_eq!(mask_secret("sk-test-abcdef1234"), "••••1234");
        assert_eq!(mask_secret("1234"), "configured");
        assert_eq!(mask_secret("ab"), "configured");
    }

    #[test]
    fn test_generate_ephemeral_token_format() {
        let t1 = generate_ephemeral_token();
        let t2 = generate_ephemeral_token();
        assert_eq!(t1.len(), 64);
        assert!(t1.chars().all(|c| c.is_ascii_hexdigit()));
        assert_ne!(t1, t2);
    }

    #[test]
    fn test_retrieve_api_key_internal_rejects_unknown_provider() {
        let res = retrieve_api_key_internal("unknown_provider_xyz");
        assert!(res.is_err());
    }

    #[test]
    fn test_windows_credential_manager_dummy_roundtrip() {
        let dummy_provider = "p01c_dummy_test_provider";
        let dummy_secret = "dummy-value-only-9876";

        let entry = Entry::new(KEYRING_SERVICE, dummy_provider).expect("create keyring entry");
        // Ensure clean state before test
        let _ = entry.delete_credential();

        entry.set_password(dummy_secret).expect("store dummy credential");
        let retrieved = entry.get_password().expect("retrieve dummy credential");
        assert_eq!(retrieved, dummy_secret);
        assert_eq!(mask_secret(&retrieved), "••••9876");

        // Delete immediately after test
        entry.delete_credential().expect("delete dummy credential");
        assert!(matches!(entry.get_password(), Err(keyring::Error::NoEntry)));
    }

    #[test]
    fn test_post_credentials_to_loopback_sends_bearer_and_json() {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind mock sidecar");
        let port = listener.local_addr().expect("local addr").port();

        let server = std::thread::spawn(move || {
            let (mut conn, _) = listener.accept().expect("accept");
            let mut buf = [0u8; 2048];
            let n = conn.read(&mut buf).expect("read request");
            let req = String::from_utf8_lossy(&buf[..n]).to_string();
            let resp = "HTTP/1.1 200 OK\r\nContent-Length: 15\r\nConnection: close\r\n\r\n{\"status\":\"ok\"}";
            conn.write_all(resp.as_bytes()).expect("write response");
            req
        });

        let mut creds = HashMap::new();
        creds.insert("deepgram".to_string(), "dg-secret-123".to_string());
        let res = post_credentials_to_loopback(port, "test-bearer-token", &creds);
        assert!(res.is_ok());

        let captured = server.join().expect("join server");
        assert!(captured.starts_with("POST /internal/credentials HTTP/1.1\r\n"));
        assert!(captured.contains("Authorization: Bearer test-bearer-token\r\n"));
        assert!(captured.contains("\"deepgram\":\"dg-secret-123\""));
    }

    #[test]
    fn test_post_credentials_to_loopback_rejects_unauthorized_status() {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind mock sidecar");
        let port = listener.local_addr().expect("local addr").port();

        let server = std::thread::spawn(move || {
            let (mut conn, _) = listener.accept().expect("accept");
            let mut buf = [0u8; 1024];
            let _ = conn.read(&mut buf);
            let resp = "HTTP/1.1 401 Unauthorized\r\nContent-Length: 0\r\nConnection: close\r\n\r\n";
            conn.write_all(resp.as_bytes()).expect("write 401");
        });

        let creds = HashMap::new();
        let res = post_credentials_to_loopback(port, "bad-token", &creds);
        assert!(res.is_err());
        server.join().expect("join server");
    }
}
