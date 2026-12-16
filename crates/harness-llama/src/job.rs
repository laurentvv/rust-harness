use anyhow::{Context, Result};
use std::mem::size_of;

#[cfg(windows)]
use windows_sys::Win32::Foundation::{CloseHandle, HANDLE, INVALID_HANDLE_VALUE};
#[cfg(windows)]
use windows_sys::Win32::System::JobObjects::{
    AssignProcessToJobObject, CreateJobObjectW, JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE,
    JOBOBJECT_EXTENDED_LIMIT_INFORMATION, JobObjectExtendedLimitInformation,
    SetInformationJobObject,
};
#[cfg(windows)]
use windows_sys::Win32::System::Threading::{OpenProcess, PROCESS_SET_QUOTA, PROCESS_TERMINATE};

/// RAII Win32 Job Object configured with `JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE`.
///
/// Any child process assigned to this job (including `llama-server.exe` and spawned shells)
/// is automatically terminated by the OS if `rust-harness` exits or crashes.
pub struct KillOnCloseJob {
    #[cfg(windows)]
    handle: HANDLE,
}

#[cfg(windows)]
// SAFETY: Win32 job object handles are thread-safe kernel handles and closed once on Drop.
unsafe impl Send for KillOnCloseJob {}
#[cfg(windows)]
unsafe impl Sync for KillOnCloseJob {}

impl KillOnCloseJob {
    /// Creates a new anonymous Win32 Job Object with kill-on-close semantics.
    pub fn new() -> Result<Self> {
        #[cfg(windows)]
        {
            // SAFETY: Null security attributes and null name create an unnamed private job object.
            let handle = unsafe { CreateJobObjectW(std::ptr::null(), std::ptr::null()) };
            if handle.is_null() || handle == INVALID_HANDLE_VALUE {
                return Err(std::io::Error::last_os_error()).context("CreateJobObjectW failed");
            }
            let mut info: JOBOBJECT_EXTENDED_LIMIT_INFORMATION = unsafe { std::mem::zeroed() };
            info.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
            let ok = unsafe {
                SetInformationJobObject(
                    handle,
                    JobObjectExtendedLimitInformation,
                    (&raw const info).cast(),
                    size_of::<JOBOBJECT_EXTENDED_LIMIT_INFORMATION>() as u32,
                )
            };
            if ok == 0 {
                let err = std::io::Error::last_os_error();
                unsafe { CloseHandle(handle) };
                return Err(err).context("SetInformationJobObject failed");
            }
            Ok(Self { handle })
        }
        #[cfg(not(windows))]
        {
            Ok(Self {})
        }
    }

    /// Assigns an existing OS process ID to this Job Object.
    pub fn assign_pid(&self, pid: u32) -> Result<()> {
        #[cfg(windows)]
        {
            // SAFETY: Opens the target process only with quota/terminate rights needed for AssignProcessToJobObject.
            let proc_handle = unsafe { OpenProcess(PROCESS_SET_QUOTA | PROCESS_TERMINATE, 0, pid) };
            if proc_handle.is_null() || proc_handle == INVALID_HANDLE_VALUE {
                return Err(std::io::Error::last_os_error())
                    .with_context(|| format!("OpenProcess({pid}) failed"));
            }
            let ok = unsafe { AssignProcessToJobObject(self.handle, proc_handle) };
            let err = if ok == 0 {
                Some(std::io::Error::last_os_error())
            } else {
                None
            };
            unsafe { CloseHandle(proc_handle) };
            if let Some(e) = err {
                return Err(e).with_context(|| format!("AssignProcessToJobObject({pid}) failed"));
            }
            Ok(())
        }
        #[cfg(not(windows))]
        {
            let _ = pid;
            Ok(())
        }
    }
}

#[cfg(windows)]
impl Drop for KillOnCloseJob {
    fn drop(&mut self) {
        if !self.handle.is_null() && self.handle != INVALID_HANDLE_VALUE {
            unsafe {
                CloseHandle(self.handle);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn creates_and_drops_job_object() {
        let job = KillOnCloseJob::new().expect("create job object");
        drop(job);
    }
}
