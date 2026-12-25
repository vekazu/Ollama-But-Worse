//! Agent tools, screen control, attachments and voice. Windows parts are in `win`.
use std::fs::{self, File};
use std::io::{Cursor, Read};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering::SeqCst};
use std::thread::sleep;
use std::time::{Duration, Instant};

use base64::{engine::general_purpose::STANDARD, Engine};
use serde_json::{json, Value};

use crate::backend::home;

pub const MAX_STEPS: usize = 15; // tool rounds per message
const MAX_OUTPUT: usize = 8000; // characters returned by a tool
const MAX_FILE: usize = 20000; // characters read from an attached file

pub const INFO: &[&str] = &["fetch_url"];
pub const PC: &[&str] = &["list_files", "read_file", "write_file", "run_command", "see_screen", "click", "type_text", "press_keys"];
pub const LOW: &[&str] = &["fetch_url", "list_files", "read_file", "write_file", "run_command"];

pub fn schema(name: &str) -> Value {
    let (text, args): (&str, &[&str]) = match name {
        "list_files" => ("List a folder", &["path"]),
        "read_file" => ("Read a text file", &["path"]),
        "write_file" => ("Create or overwrite a text file", &["path", "content"]),
        "run_command" => ("Run a PowerShell command", &["command"]),
        "fetch_url" => ("Download a web page as text", &["url"]),
        "see_screen" => ("Take a screenshot of the main screen", &[]),
        "click" => ("Left click. x and y go from 0 to 1000 across the last screenshot (0,0 is top left)", &["x", "y"]),
        "type_text" => ("Type text into the focused window", &["text"]),
        _ => ("Press a key or combination such as enter or ctrl+s", &["keys"]),
    };
    let props: serde_json::Map<String, Value> = args.iter().map(|a| (a.to_string(), json!({"type": "string"}))).collect();
    json!({"type": "function", "function": {"name": name, "description": text,
        "parameters": {"type": "object", "required": args, "properties": props}}})
}

/// Research fetches freely; every other action but listing needs approval.
pub fn needs_approval(name: &str, allowed: &[&str]) -> bool {
    name != "list_files" && allowed != INFO
}

fn cut(text: &str, max: usize) -> String {
    text.chars().take(max).collect()
}

/// Runs one tool. A screenshot also comes back as a data URL in `shot`.
pub fn run(name: &str, args: &Value, folder: &Path, cancel: &AtomicBool, shot: &mut Option<String>) -> String {
    let arg = |key: &str| match &args[key] {
        Value::String(s) => s.clone(),
        other => other.to_string(),
    };
    let path = || folder.join(if args["path"].is_string() { arg("path") } else { ".".into() });
    let result: Result<String, String> = (|| {
        let io = |e: std::io::Error| e.to_string();
        Ok(match name {
            "list_files" => fs::read_dir(path()).map_err(io)?.flatten()
                .map(|e| e.file_name().to_string_lossy().into_owned()).collect::<Vec<_>>().join("\n"),
            "read_file" => String::from_utf8_lossy(&fs::read(path()).map_err(io)?).into_owned(),
            "write_file" => {
                let target = path();
                fs::create_dir_all(target.parent().unwrap_or(folder)).map_err(io)?;
                fs::write(&target, arg("content")).map_err(io)?;
                format!("Saved {}", target.display())
            }
            "run_command" => powershell(&arg("command"), folder, cancel)?,
            "fetch_url" => fetch(&arg("url"))?,
            "see_screen" => on_desktop(|| {
                let (width, height, rgb) = crate::win::screenshot()?;
                let image = image::RgbImage::from_raw(width, height, rgb).ok_or("Bad screenshot")?;
                let small = image::imageops::resize(&image, 1280, height * 1280 / width, image::imageops::FilterType::Triangle);
                let size = format!("Screenshot taken, size 1280x{}.", small.height());
                *shot = Some(data_url("jpeg", &encode(small.into(), image::ImageFormat::Jpeg)?));
                Ok(size)
            })?,
            "click" => {
                let at = |key| arg(key).trim().parse::<f32>().map_err(|_| "x and y must be numbers".to_string());
                let (x, y) = (at("x")?, at("y")?);
                on_desktop(|| crate::win::click(x / 1000.0, y / 1000.0).map(|_| "Clicked.".into()))?
            }
            "type_text" => on_desktop(|| crate::win::type_text(&arg("text")).map(|_| "Typed.".into()))?,
            "press_keys" => on_desktop(|| crate::win::press_keys(&arg("keys")).map(|_| "Pressed.".into()))?,
            _ => return Err("Unknown tool".into()),
        })
    })();
    cut(&result.unwrap_or_else(|e| format!("Tool error: {e}")), MAX_OUTPUT)
}

/// Hides this window so it is not captured, clicked or typed into.
fn on_desktop(action: impl FnOnce() -> Result<String, String>) -> Result<String, String> {
    crate::win::show(false);
    sleep(Duration::from_millis(800));
    let result = action();
    crate::win::show(true);
    result
}

fn powershell(command: &str, folder: &Path, cancel: &AtomicBool) -> Result<String, String> {
    let out = std::env::temp_dir().join("ai_hub_command.txt");
    let file = File::create(&out).map_err(|e| e.to_string())?;
    let mut cmd = Command::new("powershell");
    cmd.args(["-NoProfile", "-Command", command]).current_dir(folder).stdin(Stdio::null())
        .stdout(file.try_clone().map_err(|e| e.to_string())?).stderr(file);
    hide(&mut cmd);
    let mut child = cmd.spawn().map_err(|e| e.to_string())?;
    let started = Instant::now();
    let status = loop {
        if let Some(status) = child.try_wait().map_err(|e| e.to_string())? {
            break status;
        }
        if cancel.load(SeqCst) || started.elapsed() > Duration::from_secs(300) {
            let _ = child.kill();
            return Err("Command stopped.".into());
        }
        sleep(Duration::from_millis(100));
    };
    let text = String::from_utf8_lossy(&fs::read(&out).unwrap_or_default()).into_owned();
    Ok(if text.is_empty() { format!("Exit code {}", status.code().unwrap_or(-1)) } else { text })
}

/// No console window for helper programs.
pub fn hide(_cmd: &mut Command) {
    #[cfg(windows)]
    std::os::windows::process::CommandExt::creation_flags(_cmd, 0x0800_0000);
}

fn fetch(url: &str) -> Result<String, String> {
    if !url.starts_with("http://") && !url.starts_with("https://") {
        return Err("Only web addresses are allowed.".into());
    }
    let res = ureq::get(url).set("User-Agent", "Mozilla/5.0").timeout(Duration::from_secs(30)).call().map_err(|e| e.to_string())?;
    let mut bytes = Vec::new();
    res.into_reader().take(2_000_000).read_to_end(&mut bytes).map_err(|e| e.to_string())?;
    Ok(plain_text(&String::from_utf8_lossy(&bytes)))
}

/// Strips scripts, styles and tags from a page.
fn plain_text(page: &str) -> String {
    let (mut out, mut rest) = (String::new(), page);
    while let Some(start) = rest.find('<') {
        out.push_str(&rest[..start]);
        out.push(' ');
        rest = &rest[start..];
        let lower = rest.get(..7).unwrap_or(rest).to_ascii_lowercase();
        let end = if lower.starts_with("<script") {
            "</script>"
        } else if lower.starts_with("<style") {
            "</style>"
        } else {
            ">"
        };
        let found = rest.to_ascii_lowercase().find(end);
        rest = found.map_or("", |i| &rest[i + end.len()..]);
    }
    out.push_str(rest);
    let out = out.replace("&nbsp;", " ").replace("&lt;", "<").replace("&gt;", ">").replace("&quot;", "\"").replace("&#39;", "'").replace("&amp;", "&");
    out.split_whitespace().collect::<Vec<_>>().join(" ")
}

pub fn data_url(kind: &str, bytes: &[u8]) -> String {
    format!("data:image/{kind};base64,{}", STANDARD.encode(bytes))
}

fn encode(image: image::DynamicImage, format: image::ImageFormat) -> Result<Vec<u8>, String> {
    let mut bytes = Cursor::new(Vec::new());
    image.write_to(&mut bytes, format).map_err(|e| e.to_string())?;
    Ok(bytes.into_inner())
}

/// A copied picture (Win+Shift+S or Print Screen) as a PNG data URL.
pub fn clipboard_picture() -> Option<String> {
    let mut clipboard = arboard::Clipboard::new().ok()?;
    if clipboard.get_text().is_ok_and(|t| !t.is_empty()) {
        return None; // text pastes as usual
    }
    let copied = clipboard.get_image().ok()?;
    let mut pixels = copied.bytes.into_owned();
    pixels.chunks_exact_mut(4).for_each(|p| p[3] = 255);
    let image = image::RgbaImage::from_raw(copied.width as u32, copied.height as u32, pixels)?;
    Some(data_url("png", &encode(image.into(), image::ImageFormat::Png).ok()?))
}

pub fn read_picture(path: &Path) -> Result<String, String> {
    let png = path.extension().is_some_and(|e| e.eq_ignore_ascii_case("png"));
    Ok(data_url(if png { "png" } else { "jpeg" }, &fs::read(path).map_err(|e| e.to_string())?))
}

/// (file name, text) for an attached text file.
pub fn read_attachment(path: &Path) -> Result<(String, String), String> {
    let name = path.file_name().unwrap_or_default().to_string_lossy().into_owned();
    let bytes = fs::read(path).map_err(|e| e.to_string())?;
    if bytes.contains(&0) {
        return Err(format!("{name} is not a text file."));
    }
    let all = String::from_utf8_lossy(&bytes);
    let mut text = cut(&all, MAX_FILE);
    if text.len() < all.len() {
        text.push_str("\n(file cut off here)");
    }
    Ok((name, text))
}

pub fn whisper() -> (PathBuf, PathBuf) {
    (home().join("whisper").join("whisper-cli.exe"), home().join("models").join("Voice").join("ggml-large-v3-turbo-q8_0.bin"))
}

/// Command line that downloads whatever voice input is missing.
pub fn voice_install_steps() -> Result<String, String> {
    let (program, model) = whisper();
    let folder = program.parent().unwrap();
    fs::create_dir_all(folder).map_err(|e| e.to_string())?;
    fs::create_dir_all(model.parent().unwrap()).map_err(|e| e.to_string())?;
    let mut steps = Vec::new();
    if !program.exists() {
        let zip = home().join("whisper.zip").display().to_string();
        steps.push(format!("curl.exe -f -L -o \"{zip}\" \"https://github.com/ggml-org/whisper.cpp/releases/download/b5454/whisper-bin-x64.zip\""));
        steps.push(format!("tar.exe -xf \"{zip}\" -C \"{}\" --strip-components=1 && del \"{zip}\"", folder.display()));
    }
    if !model.exists() {
        let file = model.display();
        steps.push(format!("curl.exe -f -L -C - -o \"{file}.part\" \"https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-large-v3-turbo-q8_0.bin\" && move /y \"{file}.part\" \"{file}\""));
    }
    Ok(steps.join(" && "))
}

/// Turns a recording into text.
pub fn transcribe(wav: &Path) -> Result<String, String> {
    let (program, model) = whisper();
    let mut cmd = Command::new(program);
    cmd.arg("-m").arg(model).arg("-f").arg(wav).args(["-l", "auto", "-nt", "-np"]);
    hide(&mut cmd);
    let out = cmd.output().map_err(|e| e.to_string())?;
    let _ = fs::remove_file(wav);
    if !out.status.success() {
        return Err(cut(&String::from_utf8_lossy(&out.stderr), 500));
    }
    Ok(String::from_utf8_lossy(&out.stdout).split_whitespace().collect::<Vec<_>>().join(" "))
}