// Attribution: Keyring credential storage pattern adapted from
// justQrius/live_interview_agent (MIT, commit 772ba4e, Copyright (c) 2026 Live Interview Agent).
// Sidecar management redesigned for automated ephemeral port + 256-bit bearer token auth.

use keyring::Entry;
use rand::RngCore;
use serde::Serialize;
use std::net::TcpListener;
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::sync::Mutex;
use tauri::{Manager, RunEvent, State};

const KEYRING_SERVICE: &str = "com.p00.ai-interview-copilot";
const KNOWN_PROVIDERS: &[&str] = &["deepgram", "assemblyai", "groq", "cerebras", "gemini", "openai", "anthropic"];

pub struct SidecarState {
    pub port: u16,
    pub token: String,
    pub child: Mutex<Option<Child>>,
}

#[derive(Serialize)]
pub struct SidecarInfo {
    pub port: u16,
    pub token: String,
    pub running: bool,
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
    cmd.current_dir(&sidecar_dir)
        .args(["-m", "app.main", "--host", "127.0.0.1", "--port", &port.to_string()])
        .env("P00_SIDECAR_TOKEN", token)
        .env("PYTHONUNBUFFERED", "1")
        .stdout(Stdio::inherit())
        .stderr(Stdio::inherit());
    cmd.spawn().map_err(|e| format!("Failed to spawn Python sidecar ({:?}): {}", python_exe, e))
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

#[tauri::command]
fn retrieve_api_key(provider: String) -> Result<Option<String>, String> {
    if !KNOWN_PROVIDERS.contains(&provider.as_str()) {
        return Err(format!("Unsupported provider: {}", provider));
    }
    let entry = Entry::new(KEYRING_SERVICE, &provider).map_err(|e| e.to_string())?;
    match entry.get_password() {
        Ok(pw) => Ok(Some(pw)),
        Err(keyring::Error::NoEntry) => Ok(None),
        Err(e) => Err(e.to_string()),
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
fn list_configured_providers() -> Vec<String> {
    KNOWN_PROVIDERS
        .iter()
        .filter(|&&p| {
            Entry::new(KEYRING_SERVICE, p)
                .and_then(|e| e.get_password())
                .is_ok()
        })
        .map(|s| (*s).to_string())
        .collect()
}

pub fn run() {
    let port = find_free_port().unwrap_or(8765);
    let token = generate_ephemeral_token();
    let child = spawn_sidecar(port, &token).ok();

    let app = tauri::Builder::default()
        .manage(SidecarState {
            port,
            token,
            child: Mutex::new(child),
        })
        .invoke_handler(tauri::generate_handler![
            get_sidecar_info,
            store_api_key,
            retrieve_api_key,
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
