// screenpipe — AI that knows everything you've seen, said, or heard
// https://screenpipe.com

//! Bounded subprocess execution with concurrent pipe draining and
//! process-tree cleanup.
//!
//! [`run_command_output_with_timeout`] fixes two failure modes of the naive
//! "spawn, poll, read the pipes after exit" pattern that package installers
//! (bun/npm) used to hit:
//!
//! * **Pipe deadlock** — stdout and stderr are drained on separate threads
//!   while the child runs. A child that fills one pipe buffer (~64KB) while
//!   the parent is busy with the other pipe — or reads neither until exit —
//!   blocks forever in `write()`, and the parent blocks forever in `wait()`.
//! * **Child-only kill** — on timeout the whole process tree is terminated.
//!   On Windows the child is assigned to a Job Object with
//!   `JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE`, so grandchildren (npm/bun shims)
//!   die with it; the post-kill wait is bounded by a deadline and escalates
//!   instead of hanging. On non-Windows platforms the direct child is
//!   SIGKILLed (std `Child::kill`), which is the pre-existing behavior.

use std::io::Read;
use std::process::{Child, Command, Output, Stdio};
use std::time::{Duration, Instant};

/// How often the wait loop polls `try_wait`.
const POLL_INTERVAL: Duration = Duration::from_millis(100);
/// After the kill signal, how long to wait for the child to reap before
/// escalating the kill.
const POST_KILL_GRACE: Duration = Duration::from_secs(5);
/// Final bounded reap attempt after the escalated kill. Never blocks
/// indefinitely — a wedged uninterruptible child must not hang the caller.
const POST_ESCALATION_GRACE: Duration = Duration::from_secs(1);
/// After the child exits, how long to keep collecting drained pipe output.
/// Bounded so a grandchild that inherited a pipe handle and stayed alive
/// cannot hang the caller after the direct child exited.
const DRAIN_GRACE: Duration = Duration::from_secs(5);

/// Owns a Windows Job Object configured with `JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE`,
/// with the child process assigned to it. Terminating the job — or dropping
/// the guard, which closes the handle — kills every process still assigned:
/// the direct child AND its grandchildren.
#[cfg(windows)]
struct KillOnCloseJob(windows_sys::Win32::Foundation::HANDLE);

#[cfg(windows)]
impl KillOnCloseJob {
    fn assign(child: &Child) -> std::io::Result<Self> {
        use std::mem::{size_of, zeroed};
        use std::ptr;
        use windows_sys::Win32::Foundation::CloseHandle;
        use windows_sys::Win32::System::JobObjects::{
            AssignProcessToJobObject, CreateJobObjectW, JobObjectExtendedLimitInformation,
            SetInformationJobObject, JOBOBJECT_EXTENDED_LIMIT_INFORMATION,
            JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE,
        };
        use windows_sys::Win32::System::Threading::{
            OpenProcess, PROCESS_SET_QUOTA, PROCESS_TERMINATE,
        };

        unsafe {
            // std::process::Child does not expose its process handle, so open
            // one by pid with the access rights job assignment requires.
            let process_handle = OpenProcess(
                PROCESS_SET_QUOTA | PROCESS_TERMINATE,
                0,
                child.id(),
            );
            if process_handle.is_null() {
                return Err(std::io::Error::last_os_error());
            }

            let handle = CreateJobObjectW(ptr::null(), ptr::null());
            if handle.is_null() {
                let error = std::io::Error::last_os_error();
                CloseHandle(process_handle);
                return Err(error);
            }

            let mut limits: JOBOBJECT_EXTENDED_LIMIT_INFORMATION = zeroed();
            limits.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
            if SetInformationJobObject(
                handle,
                JobObjectExtendedLimitInformation,
                &limits as *const _ as *const std::ffi::c_void,
                size_of::<JOBOBJECT_EXTENDED_LIMIT_INFORMATION>() as u32,
            ) == 0
            {
                let error = std::io::Error::last_os_error();
                CloseHandle(process_handle);
                CloseHandle(handle);
                return Err(error);
            }

            if AssignProcessToJobObject(handle, process_handle) == 0 {
                let error = std::io::Error::last_os_error();
                CloseHandle(process_handle);
                CloseHandle(handle);
                return Err(error);
            }
            CloseHandle(process_handle);

            Ok(Self(handle))
        }
    }

    /// Immediately terminate every process still assigned to the job.
    fn terminate_tree(&self) {
        unsafe {
            windows_sys::Win32::System::JobObjects::TerminateJobObject(self.0, 1);
        }
    }
}

#[cfg(windows)]
impl Drop for KillOnCloseJob {
    fn drop(&mut self) {
        unsafe {
            // KILL_ON_JOB_CLOSE makes CloseHandle the backstop termination
            // request for every process still assigned to the job.
            windows_sys::Win32::Foundation::CloseHandle(self.0);
        }
    }
}

/// Kill the child (after running `terminate_tree`, which kills the whole
/// tree on Windows) and reap it within a bounded deadline, escalating the
/// kill once if the grace period expires. Never blocks indefinitely.
fn terminate_and_reap_bounded(child: &mut Child, terminate_tree: &dyn Fn()) {
    terminate_tree();
    let _ = child.kill();

    let deadline = Instant::now() + POST_KILL_GRACE;
    while Instant::now() < deadline {
        match child.try_wait() {
            Ok(Some(_)) => return,
            Ok(None) => std::thread::sleep(POLL_INTERVAL),
            Err(_) => return,
        }
    }

    // Escalate: force-kill again (SIGKILL on unix, TerminateProcess on
    // Windows) and re-terminate the job tree, then give the OS one final
    // bounded moment to reap. We still do not wait forever.
    terminate_tree();
    let _ = child.kill();
    let deadline = Instant::now() + POST_ESCALATION_GRACE;
    while Instant::now() < deadline {
        match child.try_wait() {
            Ok(Some(_)) => return,
            Ok(None) => std::thread::sleep(POLL_INTERVAL),
            Err(_) => return,
        }
    }
}

/// Spawn `cmd` with piped stdout/stderr, drain both pipes CONCURRENTLY while
/// it runs, and fail if it runs longer than `timeout`.
///
/// On timeout the whole process tree is killed (Windows Job Object with
/// KILL_ON_JOB_CLOSE; direct-child kill elsewhere) and the post-kill wait is
/// bounded with an escalating deadline, so a wedged installer can neither
/// deadlock the drain nor hang the caller forever.
///
/// The no-window creation flag is applied here, at spawn, so callers cannot
/// forget it.
pub fn run_command_output_with_timeout(
    cmd: &mut Command,
    timeout: Duration,
) -> Result<Output, String> {
    crate::no_window::apply_no_window(cmd);
    let mut child = cmd
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| format!("failed to spawn: {e}"))?;

    // Drain stdout and stderr on separate threads WHILE the child runs.
    // Reading them sequentially — or only after exit — deadlocks any child
    // that fills one pipe buffer while we are busy with the other: the child
    // blocks in write(), we block in wait(). Each thread sends its buffer
    // over a channel so the collector can bound its wait.
    let (drain_tx, drain_rx) = std::sync::mpsc::channel::<(bool, Vec<u8>)>();
    let mut drain_threads = 0usize;
    if let Some(mut pipe) = child.stdout.take() {
        let tx = drain_tx.clone();
        std::thread::spawn(move || {
            let mut buf = Vec::new();
            let _ = pipe.read_to_end(&mut buf);
            let _ = tx.send((false, buf));
        });
        drain_threads += 1;
    }
    if let Some(mut pipe) = child.stderr.take() {
        let tx = drain_tx.clone();
        std::thread::spawn(move || {
            let mut buf = Vec::new();
            let _ = pipe.read_to_end(&mut buf);
            let _ = tx.send((true, buf));
        });
        drain_threads += 1;
    }
    drop(drain_tx);

    // Contain the whole tree, not just the direct child: installers (bun,
    // npm shims) spawn grandchildren that would otherwise survive a
    // child-only kill and keep holding the pipes and the install lease.
    #[cfg(windows)]
    let job = match KillOnCloseJob::assign(&child) {
        Ok(job) => Some(job),
        Err(e) => {
            // Containment is best-effort: a failure here must not stop the
            // install, but the timeout path still kills the direct child and
            // bounds the wait.
            tracing::warn!(
                "failed to assign child to a kill-on-close job object: {e}; timeout will kill only the direct child"
            );
            None
        }
    };
    #[cfg(windows)]
    let terminate_tree = || {
        if let Some(job) = &job {
            job.terminate_tree();
        }
    };
    #[cfg(not(windows))]
    let terminate_tree = || {};

    let deadline = Instant::now() + timeout;
    let status = loop {
        match child.try_wait() {
            Ok(Some(status)) => break status,
            Ok(None) => {}
            Err(e) => {
                terminate_and_reap_bounded(&mut child, &terminate_tree);
                return Err(format!("wait failed: {e}"));
            }
        }
        if Instant::now() >= deadline {
            terminate_and_reap_bounded(&mut child, &terminate_tree);
            return Err(format!(
                "command timed out after {}s and was killed",
                timeout.as_secs()
            ));
        }
        std::thread::sleep(POLL_INTERVAL);
    };

    // Collect the drained output, bounded: a grandchild that inherited a
    // pipe handle and is still alive must not hang us after the direct child
    // exited. On the timeout path we returned already; any drain thread still
    // blocked on a surviving grandchild's pipe ends when that process dies.
    let mut stdout = Vec::new();
    let mut stderr = Vec::new();
    let drain_deadline = Instant::now() + DRAIN_GRACE;
    for _ in 0..drain_threads {
        let remaining = drain_deadline.saturating_duration_since(Instant::now());
        if remaining.is_zero() {
            break;
        }
        match drain_rx.recv_timeout(remaining) {
            Ok((is_stderr, buf)) => {
                if is_stderr {
                    stderr = buf;
                } else {
                    stdout = buf;
                }
            }
            Err(_) => break,
        }
    }

    Ok(Output {
        status,
        stdout,
        stderr,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    /// Env var that turns this test binary into a fake child process.
    const FAKE_CHILD_ENV: &str = "SCREENPIPE_TEST_FAKE_CHILD_MODE";
    /// Env var carrying a side-channel file path for the fake child.
    const PID_FILE_ENV: &str = "SCREENPIPE_TEST_FAKE_CHILD_PID_FILE";

    /// Runs ONLY when this binary is re-executed as a fake child (env var
    /// set); returns immediately in the normal test run.
    #[test]
    fn fake_child_entrypoint() {
        let Ok(mode) = std::env::var(FAKE_CHILD_ENV) else {
            return;
        };
        match mode.as_str() {
            // Flood BOTH pipes far past the OS pipe buffer (~64KB). A parent
            // that drains the pipes sequentially — or only after exit —
            // deadlocks here: the child blocks in write(), the parent in
            // wait() until the timeout kills it.
            "flood" => {
                let stdout = std::io::stdout();
                let stderr = std::io::stderr();
                let mut out = stdout.lock();
                let mut err = stderr.lock();
                for i in 0..20_000u32 {
                    writeln!(out, "stdout-line-{i}-padding-padding-padding").unwrap();
                    writeln!(err, "stderr-line-{i}-padding-padding-padding").unwrap();
                }
                out.flush().unwrap();
                err.flush().unwrap();
                std::process::exit(0);
            }
            // Write a marker, then hang until killed.
            "hang" => {
                println!("hang-marker");
                let _ = std::io::stdout().flush();
                std::thread::sleep(Duration::from_secs(120));
                std::process::exit(0);
            }
            // Spawn a grandchild that hangs, record both pids to a side
            // file, then hang ourselves. Proves the timeout kills the whole
            // TREE, not just the direct child.
            "tree" => {
                let exe = std::env::current_exe().unwrap();
                let mut grandchild_cmd = crate::no_window::no_window_command(exe);
                let grandchild = grandchild_cmd
                    .arg("process_output::tests::fake_child_entrypoint")
                    .arg("--exact")
                    .arg("--nocapture")
                    .env(FAKE_CHILD_ENV, "hang")
                    .stdout(Stdio::null())
                    .stderr(Stdio::null())
                    .spawn()
                    .expect("spawn grandchild");
                let pid_file = std::env::var(PID_FILE_ENV).unwrap();
                std::fs::write(
                    &pid_file,
                    format!("{} {}", std::process::id(), grandchild.id()),
                )
                .unwrap();
                std::thread::sleep(Duration::from_secs(120));
                std::process::exit(0);
            }
            other => panic!("unknown fake child mode {other}"),
        }
    }

    fn fake_child_command(mode: &str) -> Command {
        let mut cmd = crate::no_window::no_window_command(std::env::current_exe().unwrap());
        cmd.arg("process_output::tests::fake_child_entrypoint")
            .arg("--exact")
            .arg("--nocapture")
            .env(FAKE_CHILD_ENV, mode);
        cmd
    }

    /// True if the process is still running. On Windows a plain OpenProcess
    /// succeeds for a terminated process whose object is still held open, so
    /// liveness means the exit code is still STILL_ACTIVE.
    #[cfg(windows)]
    fn process_alive(pid: u32) -> bool {
        use windows_sys::Win32::Foundation::{CloseHandle, STILL_ACTIVE};
        use windows_sys::Win32::System::Threading::{
            GetExitCodeProcess, OpenProcess, PROCESS_QUERY_LIMITED_INFORMATION,
        };
        unsafe {
            let handle = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, 0, pid);
            if handle.is_null() {
                return false;
            }
            let mut code: u32 = 0;
            let ok = GetExitCodeProcess(handle, &mut code);
            CloseHandle(handle);
            ok != 0 && code == STILL_ACTIVE as u32
        }
    }

    #[cfg(unix)]
    fn process_alive(pid: u32) -> bool {
        unsafe { libc::kill(pid as i32, 0) == 0 }
    }

    /// The core regression test for the pipe deadlock: the fake child writes
    /// ~700KB to EACH pipe. With the old drain-after-exit (or sequential)
    /// pattern the child blocks in write() once a pipe buffer fills, never
    /// exits, and the call only returns via the timeout kill — this test
    /// would fail. With concurrent drain threads it completes with both
    /// streams fully captured.
    #[test]
    fn drains_both_pipes_concurrently_without_deadlock() {
        let mut cmd = fake_child_command("flood");
        let start = Instant::now();
        let output = run_command_output_with_timeout(&mut cmd, Duration::from_secs(60))
            .expect("flooding child must not deadlock the drain");
        assert!(output.status.success());
        let stdout = String::from_utf8_lossy(&output.stdout);
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(
            stdout.contains("stdout-line-19999"),
            "stdout truncated at {} bytes",
            output.stdout.len()
        );
        assert!(
            stderr.contains("stderr-line-19999"),
            "stderr truncated at {} bytes",
            output.stderr.len()
        );
        assert!(
            start.elapsed() < Duration::from_secs(60),
            "drain took too long: {:?}",
            start.elapsed()
        );
    }

    /// A hanging child must fail with the timeout error, and the post-kill
    /// wait must be bounded: 2s timeout + 5s grace + 1s escalation plus poll
    /// overhead, so well under 15s — never the child's 120s sleep.
    #[test]
    fn timeout_kills_the_child_within_a_bounded_time() {
        let mut cmd = fake_child_command("hang");
        let start = Instant::now();
        let err = run_command_output_with_timeout(&mut cmd, Duration::from_secs(2))
            .expect_err("hanging child must time out");
        assert!(err.contains("timed out"), "unexpected error: {err}");
        let elapsed = start.elapsed();
        assert!(
            elapsed >= Duration::from_secs(2),
            "returned before the timeout: {elapsed:?}"
        );
        assert!(
            elapsed < Duration::from_secs(15),
            "post-kill wait was not bounded: {elapsed:?}"
        );
    }

    /// Windows only: the timeout must kill the whole process TREE via the
    /// job object, not just the direct child. The fake child records its own
    /// pid and its grandchild's pid to a side file, then both hang; after
    /// the timeout both must be dead. (Non-Windows keeps the pre-existing
    /// direct-child kill, so this test is cfg'd to Windows.)
    #[cfg(windows)]
    #[test]
    fn timeout_kills_the_whole_process_tree() {
        let dir = tempfile::tempdir().unwrap();
        let pid_file = dir.path().join("pids.txt");
        let mut cmd = fake_child_command("tree");
        cmd.env(PID_FILE_ENV, &pid_file);
        let err = run_command_output_with_timeout(&mut cmd, Duration::from_secs(3))
            .expect_err("hanging tree must time out");
        assert!(err.contains("timed out"), "unexpected error: {err}");

        let raw = std::fs::read_to_string(&pid_file)
            .expect("fake child did not write its pid file");
        let mut pids = raw
            .split_whitespace()
            .map(|p| p.parse::<u32>().expect("pid parses"));
        let child_pid = pids.next().expect("child pid recorded");
        let grandchild_pid = pids.next().expect("grandchild pid recorded");

        let deadline = Instant::now() + Duration::from_secs(10);
        loop {
            let child_alive = process_alive(child_pid);
            let grandchild_alive = process_alive(grandchild_pid);
            if !child_alive && !grandchild_alive {
                return;
            }
            if Instant::now() >= deadline {
                panic!(
                    "process tree survived the timeout kill: child {child_pid} alive={child_alive}, grandchild {grandchild_pid} alive={grandchild_alive}"
                );
            }
            std::thread::sleep(Duration::from_millis(100));
        }
    }
}
