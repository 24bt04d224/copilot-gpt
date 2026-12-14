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

pub struct SidecarRuntime {
    pub port: u16,
    pub child: Option<Child>,
    #[cfg(windows)]
    pub job: Option<win32_job::JobObjectGuard>,
    pub startup_error: Option<String>,
}

pub struct SidecarState {
    pub token: String,
    pub runtime: Mutex<SidecarRuntime>,
}

#[cfg(windows)]
mod win32_job {
    use std::ffi::c_void;
    use std::os::windows::io::AsRawHandle;
    use std::process::Child;

    type Handle = *mut c_void;
    type Bool = i32;
    type Dword = u32;

    const JOB_OBJECT_EXTENDED_LIMIT_INFORMATION_CLASS: u32 = 9;
    const JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE: u32 = 0x2000;

    #[repr(C)]
    #[derive(Default)]
    struct JobObjectBasicLimitInformation {
        per_process_user_time_limit: i64,
        per_job_user_time_limit: i64,
        limit_flags: u32,
        minimum_working_set_size: usize,
        maximum_working_set_size: usize,
        active_process_limit: u32,
        affinity: usize,
        priority_class: u32,
        scheduling_class: u32,
    }

    #[repr(C)]
    #[derive(Default)]
    struct IoCounters {
        read_operation_count: u64,
        write_operation_count: u64,
        other_operation_count: u64,
        read_transfer_count: u64,
        write_transfer_count: u64,
        other_transfer_count: u64,
    }

    #[repr(C)]
    #[derive(Default)]
    struct JobObjectExtendedLimitInformation {
        basic_limit_information: JobObjectBasicLimitInformation,
        io_info: IoCounters,
        process_memory_limit: usize,
        job_memory_limit: usize,
        peak_process_memory_used: usize,
        peak_job_memory_used: usize,
    }

    #[link(name = "kernel32")]
    extern "system" {
        fn CreateJobObjectW(lp_job_attributes: *mut c_void, lp_name: *const u16) -> Handle;
        fn SetInformationJobObject(
            h_job: Handle,
            job_object_information_class: u32,
            lp_job_object_information: *const c_void,
            cb_job_object_information_length: Dword,
        ) -> Bool;
        fn AssignProcessToJobObject(h_job: Handle, h_process: Handle) -> Bool;
        fn CloseHandle(h_object: Handle) -> Bool;
        fn GetLastError() -> Dword;
    }

    /// RAII wrapper around a Windows Job Object handle configured with
    /// `JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE`. Dropping this handle (or parent
    /// process termination) closes the handle and terminates all assigned processes.
    pub struct JobObjectGuard(Handle);

    // Windows kernel HANDLEs are process-wide and not thread-affine.
    unsafe impl Send for JobObjectGuard {}
    unsafe impl Sync for JobObjectGuard {}

    impl Drop for JobObjectGuard {
        fn drop(&mut self) {
            if !self.0.is_null() {
                unsafe {
                    CloseHandle(self.0);
                }
                self.0 = std::ptr::null_mut();
            }
        }
    }

    pub fn assign_child_to_new_job(child: &Child) -> Result<JobObjectGuard, String> {
        unsafe {
            let job = CreateJobObjectW(std::ptr::null_mut(), std::ptr::null());
            if job.is_null() {
                return Err(format!("CreateJobObjectW failed (GetLastError={})", GetLastError()));
            }
            let guard = JobObjectGuard(job);

            let mut info = JobObjectExtendedLimitInformation::default();
            info.basic_limit_information.limit_flags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;

            let ok_info = SetInformationJobObject(
                guard.0,
                JOB_OBJECT_EXTENDED_LIMIT_INFORMATION_CLASS,
                &info as *const _ as *const c_void,
                std::mem::size_of::<JobObjectExtendedLimitInformation>() as Dword,
            );
            if ok_info == 0 {
                return Err(format!(
                    "SetInformationJobObject failed (GetLastError={})",
                    GetLastError()
                ));
            }

            let process_handle = child.as_raw_handle() as Handle;
            let ok_assign = AssignProcessToJobObject(guard.0, process_handle);
            if ok_assign == 0 {
                return Err(format!(
                    "AssignProcessToJobObject failed (GetLastError={})",
                    GetLastError()
                ));
            }

            Ok(guard)
        }
    }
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

enum SidecarLaunch {
    BundledExe { work_dir: PathBuf, exe: PathBuf },
    PythonModule { work_dir: PathBuf, python_exe: PathBuf },
}

fn resolve_sidecar_launch() -> SidecarLaunch {
    if let Ok(exe_path) = std::env::current_exe() {
        if let Some(exe_dir) = exe_path.parent() {
            for candidate_dir in [
                exe_dir.join("resources").join("sidecar"),
                exe_dir.join("sidecar"),
                exe_dir.to_path_buf(),
            ] {
                let bundled = candidate_dir.join("ai-interview-sidecar.exe");
                if bundled.exists() {
                    return SidecarLaunch::BundledExe {
                        work_dir: candidate_dir,
                        exe: bundled,
                    };
                }
            }
        }
    }

    let mut candidates: Vec<PathBuf> = Vec::new();
    if let Ok(env_dir) = std::env::var("P00_SIDECAR_DIR") {
        let trimmed = env_dir.trim();
        if !trimmed.is_empty() {
            candidates.push(PathBuf::from(trimmed));
        }
    }
    if let Ok(exe_path) = std::env::current_exe() {
        if let Some(exe_dir) = exe_path.parent() {
            candidates.push(exe_dir.join("sidecar"));
            if let Some(parent) = exe_dir.parent() {
                candidates.push(parent.join("sidecar"));
            }
        }
    }
    if let Ok(cwd) = std::env::current_dir() {
        candidates.push(cwd.join("sidecar"));
    }
    if let Some(manifest_parent) = PathBuf::from(env!("CARGO_MANIFEST_DIR")).parent() {
        candidates.push(manifest_parent.join("sidecar"));
    }

    let sidecar_dir = candidates
        .into_iter()
        .find(|p| p.join("app").join("main.py").exists())
        .unwrap_or_else(|| PathBuf::from("sidecar"));

    let venv_python = sidecar_dir.join(".venv").join("Scripts").join("python.exe");
    let python_exe = if venv_python.exists() {
        venv_python
    } else {
        PathBuf::from("python")
    };
    SidecarLaunch::PythonModule {
        work_dir: sidecar_dir,
        python_exe,
    }
}

fn spawn_sidecar(port: u16, token: &str) -> Result<Child, String> {
    let port_str = port.to_string();
    let (work_dir, binary, args): (PathBuf, PathBuf, Vec<&str>) = match resolve_sidecar_launch() {
        SidecarLaunch::BundledExe { work_dir, exe } => (
            work_dir,
            exe,
            vec!["--host", "127.0.0.1", "--port", &port_str],
        ),
        SidecarLaunch::PythonModule { work_dir, python_exe } => (
            work_dir,
            python_exe,
            vec!["-m", "app.main", "--host", "127.0.0.1", "--port", &port_str],
        ),
    };

    let mut cmd = Command::new(&binary);
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x08000000;
        cmd.creation_flags(CREATE_NO_WINDOW);
    }
    // Security: P00_SIDECAR_TOKEN is passed exclusively via environment variable, never CLI args.
    cmd.current_dir(&work_dir)
        .args(&args)
        .env("P00_SIDECAR_TOKEN", token)
        .env("PYTHONUNBUFFERED", "1")
        .stdout(Stdio::inherit())
        .stderr(Stdio::inherit());
    cmd.spawn()
        .map_err(|e| format!("Failed to spawn Python sidecar ({}): {}", binary.display(), e))
}

fn shutdown_sidecar_runtime(rt: &mut SidecarRuntime) {
    if let Some(mut child) = rt.child.take() {
        let _ = child.kill();
        let _ = child.wait();
    }
    // Dropping the Job Object closes the kernel handle, terminating any remaining
    // descendant processes spawned by the sidecar without affecting unrelated processes.
    #[cfg(windows)]
    {
        rt.job.take();
    }
}

fn start_sidecar_with_retries(token: &str, max_attempts: usize) -> SidecarRuntime {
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
                // Attach to a Windows Job Object (KILL_ON_JOB_CLOSE) immediately after spawn.
                #[cfg(windows)]
                let job = match win32_job::assign_child_to_new_job(&child) {
                    Ok(guard) => Some(guard),
                    Err(e) => {
                        eprintln!("[sidecar] warning: failed to assign sidecar to Job Object: {}", e);
                        None
                    }
                };

                // Brief check to catch immediate bind/port-conflict or import exits.
                std::thread::sleep(Duration::from_millis(150));
                match child.try_wait() {
                    Ok(None) => {
                        return SidecarRuntime {
                            port,
                            child: Some(child),
                            #[cfg(windows)]
                            job,
                            startup_error: None,
                        };
                    }
                    Ok(Some(status)) => {
                        #[cfg(windows)]
                        drop(job);
                        last_error = Some(format!(
                            "Sidecar exited immediately on port {} with status {}",
                            port, status
                        ));
                    }
                    Err(e) => {
                        let _ = child.kill();
                        let _ = child.wait();
                        #[cfg(windows)]
                        drop(job);
                        last_error = Some(format!("Failed to inspect sidecar process: {}", e));
                    }
                }
            }
            Err(e) => {
                last_error = Some(e);
            }
        }
    }

    SidecarRuntime {
        port: last_port,
        child: None,
        #[cfg(windows)]
        job: None,
        startup_error: last_error,
    }
}

fn build_sidecar_info(token: &str, rt: &mut SidecarRuntime) -> SidecarInfo {
    let running = match rt.child.as_mut() {
        Some(child) => matches!(child.try_wait(), Ok(None)),
        None => false,
    };
    SidecarInfo {
        port: rt.port,
        token: token.to_string(),
        running,
        error: if running { None } else { rt.startup_error.clone() },
    }
}

#[tauri::command]
fn get_sidecar_info(state: State<SidecarState>) -> SidecarInfo {
    match state.runtime.lock() {
        Ok(mut rt) => build_sidecar_info(&state.token, &mut rt),
        Err(_) => SidecarInfo {
            port: 0,
            token: state.token.clone(),
            running: false,
            error: Some("Sidecar state lock poisoned".to_string()),
        },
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

fn collect_configured_credentials() -> (HashMap<String, String>, Vec<String>) {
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

    (credentials, synced_providers)
}

#[tauri::command]
fn sync_credentials_to_sidecar(state: State<SidecarState>) -> Result<SyncCredentialsResult, String> {
    let port = state
        .runtime
        .lock()
        .map(|rt| rt.port)
        .map_err(|_| "Sidecar state lock poisoned".to_string())?;
    let (credentials, synced_providers) = collect_configured_credentials();
    post_credentials_to_loopback(port, &state.token, &credentials)?;
    Ok(SyncCredentialsResult { synced_providers })
}

#[tauri::command]
fn restart_sidecar(state: State<SidecarState>) -> Result<SidecarInfo, String> {
    let mut rt = state
        .runtime
        .lock()
        .map_err(|_| "Sidecar state lock poisoned".to_string())?;
    // Cleanly terminate any existing sidecar & close its Job Object before spawning a replacement.
    shutdown_sidecar_runtime(&mut rt);

    let new_rt = start_sidecar_with_retries(&state.token, 3);
    *rt = new_rt;

    if rt.child.is_some() {
        let (credentials, _) = collect_configured_credentials();
        if !credentials.is_empty() {
            let _ = post_credentials_to_loopback(rt.port, &state.token, &credentials);
        }
    }

    Ok(build_sidecar_info(&state.token, &mut rt))
}

pub fn run() {
    let token = generate_ephemeral_token();
    let runtime = start_sidecar_with_retries(&token, 3);
    if let Some(ref err) = runtime.startup_error {
        eprintln!("[sidecar] startup failed on 127.0.0.1:{}: {}", runtime.port, err);
    }

    let app = tauri::Builder::default()
        .manage(SidecarState {
            token,
            runtime: Mutex::new(runtime),
        })
        .invoke_handler(tauri::generate_handler![
            get_sidecar_info,
            restart_sidecar,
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
                if let Ok(mut rt) = state.runtime.lock() {
                    shutdown_sidecar_runtime(&mut rt);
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

    #[cfg(windows)]
    #[test]
    fn test_windows_job_object_kills_child_on_drop() {
        let mut child = Command::new("cmd.exe")
            .args(["/C", "ping -n 31 127.0.0.1 > nul"])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .expect("spawn dummy sleep child");

        let job = win32_job::assign_child_to_new_job(&child)
            .expect("assign dummy child to Windows Job Object");

        // Confirm child is still running before dropping Job Object handle.
        std::thread::sleep(Duration::from_millis(100));
        assert!(
            matches!(child.try_wait(), Ok(None)),
            "dummy child should still be running while Job Object handle is open"
        );

        // Drop the Job Object handle -> JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE must terminate child immediately.
        drop(job);

        let mut terminated = false;
        for _ in 0..100 {
            if let Ok(Some(_)) = child.try_wait() {
                terminated = true;
                break;
            }
            std::thread::sleep(Duration::from_millis(20));
        }

        if !terminated {
            let _ = child.kill();
            let _ = child.wait();
        }
        assert!(
            terminated,
            "child process should terminate immediately when Job Object handle is closed (0 orphans)"
        );
    }
}
