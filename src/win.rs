//! Windows calls: screenshot, mouse, keyboard, microphone and file dialogs.
#![allow(dead_code)]
use std::path::PathBuf;

#[cfg(windows)]
mod os {
    use std::mem::{size_of, zeroed};
    use std::path::{Path, PathBuf};
    use std::ptr::null_mut;
    use windows_sys::Win32::Graphics::Gdi::*;
    use windows_sys::Win32::Media::Multimedia::{mciGetErrorStringW, mciSendStringW};
    use windows_sys::Win32::UI::Input::KeyboardAndMouse::*;
    use windows_sys::Win32::UI::WindowsAndMessaging::*;

    fn wide(text: &str) -> Vec<u16> {
        text.encode_utf16().chain([0]).collect()
    }

    fn screen() -> (i32, i32) {
        unsafe { (GetSystemMetrics(SM_CXSCREEN), GetSystemMetrics(SM_CYSCREEN)) }
    }

    /// (width, height, RGB pixels) of the main screen.
    pub fn screenshot() -> Result<(u32, u32, Vec<u8>), String> {
        let (w, h) = screen();
        let mut pixels = vec![0u8; (w * h * 4) as usize];
        unsafe {
            let dc = GetDC(null_mut());
            let memory = CreateCompatibleDC(dc);
            let bitmap = CreateCompatibleBitmap(dc, w, h);
            let old = SelectObject(memory, bitmap);
            let copied = BitBlt(memory, 0, 0, w, h, dc, 0, 0, SRCCOPY);
            SelectObject(memory, old);
            let mut info: BITMAPINFO = zeroed();
            info.bmiHeader = BITMAPINFOHEADER { biSize: size_of::<BITMAPINFOHEADER>() as u32, biWidth: w, biHeight: -h,
                biPlanes: 1, biBitCount: 32, biCompression: BI_RGB, ..zeroed() };
            let lines = GetDIBits(memory, bitmap, 0, h as u32, pixels.as_mut_ptr().cast(), &mut info, DIB_RGB_COLORS);
            DeleteObject(bitmap);
            DeleteDC(memory);
            ReleaseDC(null_mut(), dc);
            if copied == 0 || lines == 0 {
                return Err("Could not capture the screen".into());
            }
        }
        let rgb = pixels.chunks_exact(4).flat_map(|p| [p[2], p[1], p[0]]).collect();
        Ok((w as u32, h as u32, rgb))
    }

    fn send(inputs: &[INPUT]) -> Result<(), String> {
        let sent = unsafe { SendInput(inputs.len() as u32, inputs.as_ptr(), size_of::<INPUT>() as i32) };
        (sent as usize == inputs.len()).then_some(()).ok_or("Windows blocked the input".into())
    }

    fn key(vk: u16, scan: u16, flags: u32) -> INPUT {
        INPUT { r#type: INPUT_KEYBOARD, Anonymous: INPUT_0 { ki: KEYBDINPUT { wVk: vk, wScan: scan, dwFlags: flags, time: 0, dwExtraInfo: 0 } } }
    }

    fn mouse(flags: u32) -> INPUT {
        INPUT { r#type: INPUT_MOUSE, Anonymous: INPUT_0 { mi: MOUSEINPUT { dx: 0, dy: 0, mouseData: 0, dwFlags: flags, time: 0, dwExtraInfo: 0 } } }
    }

    pub fn click(x: f32, y: f32) -> Result<(), String> {
        let (w, h) = screen();
        unsafe { SetCursorPos((x * w as f32) as i32, (y * h as f32) as i32) };
        send(&[mouse(MOUSEEVENTF_LEFTDOWN), mouse(MOUSEEVENTF_LEFTUP)])
    }

    pub fn type_text(text: &str) -> Result<(), String> {
        for unit in text.encode_utf16() {
            if unit == b'\n' as u16 {
                send(&[key(VK_RETURN, 0, 0), key(VK_RETURN, 0, KEYEVENTF_KEYUP)])?;
            } else {
                send(&[key(0, unit, KEYEVENTF_UNICODE), key(0, unit, KEYEVENTF_UNICODE | KEYEVENTF_KEYUP)])?;
            }
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        Ok(())
    }

    fn code(name: &str) -> Option<u16> {
        Some(match name {
            "ctrl" => VK_CONTROL, "shift" => VK_SHIFT, "alt" => VK_MENU, "win" => VK_LWIN,
            "enter" => VK_RETURN, "tab" => VK_TAB, "esc" | "escape" => VK_ESCAPE, "space" => VK_SPACE,
            "backspace" => VK_BACK, "delete" => VK_DELETE, "home" => VK_HOME, "end" => VK_END,
            "up" => VK_UP, "down" => VK_DOWN, "left" => VK_LEFT, "right" => VK_RIGHT,
            "pageup" => VK_PRIOR, "pagedown" => VK_NEXT,
            f if f.len() > 1 && f.starts_with('f') => VK_F1 + f[1..].parse::<u16>().ok().filter(|n| (1..=12).contains(n))? - 1,
            c if c.chars().count() == 1 => (unsafe { VkKeyScanW(c.encode_utf16().next()?) } as u16) & 0xff,
            _ => return None,
        })
    }

    pub fn press_keys(keys: &str) -> Result<(), String> {
        let codes: Option<Vec<u16>> = keys.to_lowercase().split('+').map(|k| code(k.trim())).collect();
        let codes = codes.ok_or(format!("Unknown keys: {keys}"))?;
        let down = codes.iter().map(|c| key(*c, 0, 0));
        let up = codes.iter().rev().map(|c| key(*c, 0, KEYEVENTF_KEYUP));
        send(&down.chain(up).collect::<Vec<_>>())
    }

    /// Minimizes or restores the app window.
    pub fn show(visible: bool) {
        unsafe {
            let window = FindWindowW(std::ptr::null(), wide("AI Hub").as_ptr());
            if !window.is_null() {
                ShowWindow(window, if visible { SW_RESTORE } else { SW_MINIMIZE });
            }
        }
    }

    fn mci(command: &str) -> Result<(), String> {
        let code = unsafe { mciSendStringW(wide(command).as_ptr(), null_mut(), 0, null_mut()) };
        if code == 0 {
            return Ok(());
        }
        let mut text = [0u16; 256];
        unsafe { mciGetErrorStringW(code, text.as_mut_ptr(), 256) };
        let end = text.iter().position(|c| *c == 0).unwrap_or(0);
        Err(format!("Microphone: {}", String::from_utf16_lossy(&text[..end])))
    }

    pub fn record() -> Result<(), String> {
        mci("open new type waveaudio alias mic")?;
        // 16 kHz mono, what whisper expects
        let started = mci("set mic time format ms bitspersample 16 channels 1 samplespersec 16000 bytespersec 32000 alignment 2")
            .and_then(|_| mci("record mic"));
        if started.is_err() {
            let _ = mci("close mic");
        }
        started
    }

    pub fn stop_recording(wav: &Path) -> Result<(), String> {
        let saved = mci("stop mic").and_then(|_| mci(&format!("save mic \"{}\"", wav.display())));
        let _ = mci("close mic");
        saved
    }

    pub fn pick_files(pictures: bool) -> Vec<PathBuf> {
        let dialog = rfd::FileDialog::new();
        if pictures {
            dialog.add_filter("Pictures", &["png", "jpg", "jpeg"]).pick_files().unwrap_or_default()
        } else {
            dialog.pick_files().unwrap_or_default()
        }
    }

    pub fn pick_folder() -> Option<PathBuf> {
        rfd::FileDialog::new().pick_folder()
    }
}

#[cfg(not(windows))]
mod os {
    use std::path::{Path, PathBuf};
    const NO: &str = "Only works on Windows.";
    pub fn screenshot() -> Result<(u32, u32, Vec<u8>), String> { Err(NO.into()) }
    pub fn click(_: f32, _: f32) -> Result<(), String> { Err(NO.into()) }
    pub fn type_text(_: &str) -> Result<(), String> { Err(NO.into()) }
    pub fn press_keys(_: &str) -> Result<(), String> { Err(NO.into()) }
    pub fn show(_: bool) {}
    pub fn record() -> Result<(), String> { Err(NO.into()) }
    pub fn stop_recording(_: &Path) -> Result<(), String> { Err(NO.into()) }
    pub fn pick_files(_: bool) -> Vec<PathBuf> { Vec::new() }
    pub fn pick_folder() -> Option<PathBuf> { None }
}

pub use os::*;

pub fn documents() -> PathBuf {
    std::env::var_os("USERPROFILE").or_else(|| std::env::var_os("HOME")).map(PathBuf::from).unwrap_or_else(|| ".".into())
}