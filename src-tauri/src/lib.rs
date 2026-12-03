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
use std::net::TcpListener;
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
}
