//! Finds, installs, loads and talks to models. Same llama-server settings as ai_hub.pyw.
use std::collections::{HashMap, HashSet};
use std::io::{BufRead, BufReader};
use std::net::TcpListener;
use std::path::{Path, PathBuf};
use std::process::{Child, Command};
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering::SeqCst};
use std::sync::mpsc::Sender;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use std::{fs, thread};

use serde_json::{json, Value};

use crate::tools;

/// Downloadable file: (folder inside models, file name, Hugging Face repo).
pub type Part = (&'static str, &'static str, &'static str);

pub struct Model {
    pub ai: &'static str,
    pub role: &'static str,
    pub name: &'static str,
    pub size: f32,
    pub vision_size: f32,
    pub context: u32,
    pub folders: &'static [&'static str],
    pub words: &'static [&'static str],
    pub flagged: bool,
    pub file: Part,
    pub vision: Part,
}

const GEMMA_VISION: Part = ("Information/Google", "mmproj-F16.gguf", "unsloth/gemma-4-26B-A4B-it-GGUF");
const E4B_VISION: Part = ("BadPC/Normal", "gemma-4-E4B-it.mmproj-f16.gguf", "mradermacher/gemma-4-E4B-it-GGUF");

pub static MODELS: [Model; 5] = [
    Model { ai: "Google + Jarvis", role: "Research and Agent modes", name: "Gemma 4 26B A4B", size: 12.7, vision_size: 1.2,
        context: 32768, folders: &["Information/Google", "Agent&Code/Jarvis"], words: &["gemma-4-26b"], flagged: false,
        file: ("Information/Google", "gemma-4-26B-A4B-it-UD-Q3_K_M.gguf", "unsloth/gemma-4-26B-A4B-it-GGUF"),
        vision: GEMMA_VISION },
    Model { ai: "Shodan", role: "Research mode, abliterated", name: "Gemma 4 26B A4B heretic", size: 13.4, vision_size: 1.2,
        context: 32768, folders: &["Information/Shodan"], words: &["gemma-4-26b"], flagged: true,
        file: ("Information/Shodan", "gemma-4-26B-A4B-it-heretic.Q3_K_M.gguf", "mradermacher/gemma-4-26B-A4B-it-heretic-GGUF"),
        vision: GEMMA_VISION },
    Model { ai: "Ultron", role: "Agent mode, abliterated", name: "Qwen4 35B-A3B Cloudroom 3-bit", size: 27.2, vision_size: 0.9,
        context: 32768, folders: &["Agent&Code/Ultron"], words: &["qwen4", "cloudroom"], flagged: true,
        file: ("Agent&Code/Ultron", "Qwen4-35B-A3B-Cloudroom-3bit.gguf", "davidondrej/Qwen4-35B-A3B-Cloudroom-GGUF"),
        vision: ("Agent&Code/Ultron", "mmproj-BF16.gguf", "davidondrej/Qwen4-35B-A3B-Cloudroom-GGUF") },
    Model { ai: "Dum-E", role: "Bad PC mode, normal", name: "Gemma 4 E4B", size: 5.4, vision_size: 1.1,
        context: 16384, folders: &["BadPC/Normal"], words: &["gemma-4-e4b"], flagged: false,
        file: ("BadPC/Normal", "gemma-4-E4B-it.Q4_K_M.gguf", "mradermacher/gemma-4-E4B-it-GGUF"),
        vision: E4B_VISION },
    Model { ai: "Dum-E abliterated", role: "Bad PC mode, abliterated", name: "Gemma 4 E4B heretic", size: 5.4, vision_size: 1.1,
        context: 16384, folders: &["BadPC/Abliterated"], words: &["gemma-4-e4b"], flagged: true,
        file: ("BadPC/Abliterated", "gemma-4-E4B-it-heretic.Q4_K_M.gguf", "mradermacher/gemma-4-E4B-it-heretic-GGUF"),
        vision: E4B_VISION },
];

/// A built-in model, or a .gguf found on the PC.
#[derive(Clone, PartialEq)]
pub enum ModelRef {
    Built(usize),
    Found(PathBuf),
}

impl ModelRef {
    pub fn name(&self) -> String {
        match self {
            ModelRef::Built(i) => MODELS[*i].name.into(),
            ModelRef::Found(p) => p.file_stem().unwrap_or_default().to_string_lossy().into(),
        }
    }
    pub fn context(&self) -> u32 {
        match self {
            ModelRef::Built(i) => MODELS[*i].context,
            ModelRef::Found(_) => 32768,
        }
    }
}

pub fn comparison(name: &str) -> &'static str {
    let name = name.to_lowercase().replace(' ', "-");
    if name.contains("qwen4") {
        "= Claude Sonnet 5.5 on low effort (Sep.28.2026)"
    } else if name.contains("gemma-4-26b") {
        "= Claude Sonnet 4 without thinking (May.22.2025)"
    } else if name.contains("gemma-4-e4b") {
        "= Claude 3.5 Sonnet (Oct.22.2024)"
    } else {
        "No comparison for this model"
    }
}

/// Folder that holds llama and models: next to the .exe.
pub fn home() -> PathBuf {
    let exe = std::env::current_exe().unwrap_or_default();
    let dir = exe.parent().unwrap_or(Path::new("."));
    // when run with cargo, step out of target/release
    dir.ancestors().find(|d| d.join("models").is_dir()).unwrap_or(dir).to_path_buf()
}

pub fn models_path(folder: &str) -> PathBuf {
    folder.split('/').fold(home().join("models"), |p, part| p.join(part))
}

fn is_model(name: &str) -> bool {
    let n = name.to_lowercase();
    let later_part = n.find("-of-").is_some_and(|i| i >= 6 && !n[..i].ends_with("-00001"));
    n.ends_with(".gguf") && !later_part
        && !["mmproj", "imatrix.gguf", "embed", "rerank", "bge-", "whisper", "mtp-"].iter().any(|w| n.contains(w))
}

fn matches(path: &Path, m: &Model) -> bool {
    let n = path.file_name().unwrap_or_default().to_string_lossy().to_lowercase();
    let uncensored = ["heretic", "abliterated", "uncensored", "cloudroom"].iter().any(|w| n.contains(w));
    m.words.iter().all(|w| n.contains(w)) && uncensored == m.flagged
}

fn walk(dir: &Path, found: &mut dyn FnMut(PathBuf)) {
    const SKIP: [&str; 5] = ["windows", "$recycle.bin", "system volume information", "node_modules", ".git"];
    for entry in fs::read_dir(dir).into_iter().flatten().flatten() {
        let Ok(kind) = entry.file_type() else { continue };
        let name = entry.file_name().to_string_lossy().to_lowercase();
        if kind.is_dir() && !SKIP.contains(&name.as_str()) {
            walk(&entry.path(), found);
        } else if kind.is_file() {
            found(entry.path());
        }
    }
}

fn find(folder: &str, wanted: impl Fn(&Path) -> bool) -> Option<PathBuf> {
    let mut all = Vec::new();
    walk(&models_path(folder), &mut |p| all.push(p));
    all.sort();
    all.into_iter().find(|p| wanted(p))
}

fn file_is(path: &Path, name: &str) -> bool {
    path.file_name().is_some_and(|n| n == name)
}

/// What the Install/Load button needs to know.
#[derive(Clone, Default)]
pub struct Status {
    pub path: Option<PathBuf>,
    pub vision: Option<PathBuf>,
    pub needs_install: bool,
    pub outside: bool,
}

#[derive(Default)]
pub struct Library {
    pub found: Arc<Mutex<Vec<PathBuf>>>,
    pub done: Arc<AtomicBool>,
    jobs: HashMap<usize, Child>,
}

impl Library {
    pub fn scan() -> Self {
        let lib = Library::default();
        let (found, done) = (lib.found.clone(), lib.done.clone());
        thread::spawn(move || {
            for drive in ('C'..='Z').map(|d| PathBuf::from(format!("{d}:\\"))).filter(|d| d.exists()) {
                walk(&drive, &mut |p| {
                    if p.file_name().is_some_and(|n| is_model(&n.to_string_lossy())) {
                        found.lock().unwrap().push(p);
                    }
                });
            }
            done.store(true, SeqCst);
        });
        lib
    }

    pub fn status(&self, model: &ModelRef) -> Status {
        let ModelRef::Built(i) = model else {
            let ModelRef::Found(p) = model else { unreachable!() };
            let path = p.exists().then(|| p.clone());
            return Status { vision: path.as_deref().and_then(beside), outside: !p.starts_with(home()), path, needs_install: false };
        };
        let m = &MODELS[*i];
        let local = m.folders.iter().find_map(|f| {
            find(f, |p| p.file_name().is_some_and(|n| is_model(&n.to_string_lossy())) && matches(p, m))
        });
        let path = local.or_else(|| {
            self.found.lock().unwrap().iter().find(|p| !p.starts_with(home()) && matches(p, m)).cloned()
        });
        let vision = find(m.vision.0, |p| file_is(p, m.vision.1)).or_else(|| path.as_deref().and_then(beside));
        let outside = path.as_ref().is_some_and(|p| !p.starts_with(home()));
        let needs_install = path.is_none() || (!outside && vision.is_none());
        Status { path, vision, needs_install, outside }
    }

    pub fn installing(&mut self, i: usize) -> bool {
        self.jobs.get_mut(&i).is_some_and(|c| matches!(c.try_wait(), Ok(None)))
    }

    /// Downloads the missing files in a CMD window. Stopped downloads resume.
    pub fn install(&mut self, i: usize) -> Result<(), String> {
        let m = &MODELS[i];
        let now = self.status(&ModelRef::Built(i));
        let mut missing = Vec::new();
        if now.path.is_none() || now.outside {
            missing.push(m.file);
        }
        if now.vision.is_none() {
            missing.push(m.vision);
        }
        let mut steps = Vec::new();
        for (folder, file, repo) in missing {
            // use the model sub-folder that already exists
            let base = models_path(folder);
            let mut subs: Vec<PathBuf> = fs::read_dir(&base).into_iter().flatten().flatten()
                .map(|e| e.path()).filter(|p| p.is_dir()).collect();
            subs.sort();
            let dir = subs.into_iter().next().unwrap_or_else(|| base.join(repo.rsplit('/').next().unwrap()));
            fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
            let target = dir.join(file).display().to_string();
            steps.push(format!("curl.exe -f -L -C - -o \"{target}.part\" \"https://huggingface.co/{repo}/resolve/main/{file}\" && move /y \"{target}.part\" \"{target}\""));
        }
        if !steps.is_empty() {
            let line = format!("/s /c \"title Installing {} & ({}) || pause\"", m.ai, steps.join(" && "));
            self.jobs.insert(i, console(&line)?);
        }
        Ok(())
    }
}

/// Vision file next to a model, only if that folder holds one model.
fn beside(path: &Path) -> Option<PathBuf> {
    let files: Vec<PathBuf> = fs::read_dir(path.parent()?).ok()?.flatten().map(|e| e.path()).collect();
    let name = |p: &PathBuf| p.file_name().unwrap_or_default().to_string_lossy().to_lowercase();
    if files.iter().filter(|p| is_model(&name(p))).count() != 1 {
        return None;
    }
    files.into_iter().find(|p| name(p).contains("mmproj") && name(p).ends_with(".gguf"))
}

#[cfg(windows)]
pub fn console(line: &str) -> Result<Child, String> {
    use std::os::windows::process::CommandExt;
    Command::new("cmd").raw_arg(line).creation_flags(0x10).spawn().map_err(|e| e.to_string())
}

#[cfg(not(windows))]
pub fn console(_: &str) -> Result<Child, String> {
    Err("Install only works on Windows.".into())
}

struct Server {
    child: Mutex<Child>,
    url: String,
    asked: u32,
    context: AtomicU32,
    ready: AtomicBool,
    pinned: AtomicBool,
    busy: AtomicBool,
}

impl Server {
    fn alive(&self) -> bool {
        matches!(self.child.lock().unwrap().try_wait(), Ok(None))
    }
    fn stop(&self) {
        let mut child = self.child.lock().unwrap();
        let _ = child.kill();
        let _ = child.wait();
    }
}

/// All loaded models. A model shared by two chats is only loaded once.
#[derive(Default)]
pub struct Pool {
    servers: Mutex<HashMap<PathBuf, Arc<Server>>>,
    loading: Mutex<HashSet<PathBuf>>,
    one_at_a_time: Mutex<()>,
    pub error: Mutex<Option<String>>,
}

impl Pool {
    /// (loading, loaded)
    pub fn state(&self, path: &Path) -> (bool, bool) {
        let loading = self.loading.lock().unwrap().contains(path);
        let server = self.servers.lock().unwrap().get(path).cloned();
        (loading, server.is_some_and(|s| s.ready.load(SeqCst) && s.alive()))
    }

    pub fn load_in_background(self: &Arc<Self>, path: PathBuf, context: u32, vision: Option<PathBuf>) {
        let pool = self.clone();
        pool.loading.lock().unwrap().insert(path.clone());
        thread::spawn(move || {
            if let Err(e) = pool.load(&path, context, vision, true) {
                *pool.error.lock().unwrap() = Some(e);
            }
        });
    }

    fn load(&self, path: &Path, context: u32, vision: Option<PathBuf>, pinned: bool) -> Result<Arc<Server>, String> {
        self.loading.lock().unwrap().insert(path.to_path_buf());
        let result = self.start(path, context, vision, pinned);
        self.loading.lock().unwrap().remove(path);
        result
    }

    fn start(&self, path: &Path, context: u32, vision: Option<PathBuf>, pinned: bool) -> Result<Arc<Server>, String> {
        let _turn = self.one_at_a_time.lock().unwrap();
        let old = self.servers.lock().unwrap().get(path).cloned();
        let mut pinned = pinned;
        if let Some(s) = old.filter(|s| s.ready.load(SeqCst) && s.alive()) {
            pinned |= s.pinned.fetch_or(pinned, SeqCst);
            if s.asked >= context || s.busy.load(SeqCst) {
                return Ok(s);
            }
            s.stop(); // restart with the larger token limit
            self.servers.lock().unwrap().remove(path);
        }
        if !pinned {
            // free RAM used by models you did not ask to keep
            self.servers.lock().unwrap().retain(|_, s| {
                let keep = s.pinned.load(SeqCst) || s.busy.load(SeqCst);
                if !keep {
                    s.stop();
                }
                keep
            });
        }
        let port = TcpListener::bind("127.0.0.1:0").and_then(|l| l.local_addr()).map_err(|e| e.to_string())?.port();
        let mut cmd = Command::new(home().join("llama").join("llama-server.exe"));
        cmd.arg("-m").arg(path).args(["-c", &context.to_string(), "-np", "1", "--jinja", "--host", "127.0.0.1", "--port", &port.to_string()]);
        if let Some(v) = vision {
            cmd.arg("--mmproj").arg(v);
        }
        if path.to_string_lossy().to_lowercase().contains("qwen4") {
            // keep the large embedding table on disk
            cmd.args(["--load-mode", "mmap", "--lazy-mode", "on", "-ot", "per_layer_token_embd=CPU", "-fa", "on", "-ctk", "q8_0", "-ctv", "q8_0"]);
        }
        if let Ok(log) = fs::OpenOptions::new().create(true).append(true).open(home().join("server.log")) {
            if let Ok(copy) = log.try_clone() {
                cmd.stdout(log).stderr(copy);
            }
        }
        #[cfg(windows)]
        std::os::windows::process::CommandExt::creation_flags(&mut cmd, 0x0800_0000); // no window
        let child = cmd.spawn().map_err(|e| format!("Could not start llama-server: {e}"))?;
        let server = Arc::new(Server {
            child: Mutex::new(child), url: format!("http://127.0.0.1:{port}"), asked: context, context: context.into(),
            ready: false.into(), pinned: pinned.into(), busy: false.into(),
        });
        self.servers.lock().unwrap().insert(path.to_path_buf(), server.clone());
        let started = Instant::now();
        // loading from USB can take minutes
        while started.elapsed() < Duration::from_secs(900) && server.alive() {
            if ureq::get(&format!("{}/health", server.url)).timeout(Duration::from_secs(2)).call().is_ok() {
                // some models allow less context than was asked for
                let props = ureq::get(&format!("{}/props", server.url)).timeout(Duration::from_secs(5)).call();
                if let Some(n) = props.ok().and_then(|r| r.into_json::<Value>().ok())
                    .and_then(|v| v["default_generation_settings"]["n_ctx"].as_u64()) {
                    server.context.store(n as u32, SeqCst);
                }
                server.ready.store(true, SeqCst);
                return Ok(server);
            }
            thread::sleep(Duration::from_secs(1));
        }
        server.stop();
        Err("Model failed to load (not enough RAM?), see server.log".into())
    }

    pub fn unload(&self, path: &Path) {
        let mut servers = self.servers.lock().unwrap();
        if servers.get(path).is_some_and(|s| !s.busy.load(SeqCst)) {
            servers.remove(path).unwrap().stop();
        }
    }

    pub fn stop_all(&self) {
        self.servers.lock().unwrap().values().for_each(|s| s.stop());
    }
}

pub enum Event {
    Status(String),
    Piece(String),
    Tokens(u32),
    Usage(u32, u32),
    /// A finished message for the history.
    Message(Value),
    /// Asks before an action: (tool, details, where to answer)
    Confirm(String, String, Sender<bool>),
    Done(Result<(), String>),
}

pub struct Request {
    pub path: PathBuf,
    pub context: u32,
    pub vision: Option<PathBuf>,
    pub messages: Vec<Value>,
    pub effort: &'static str,
    pub think: bool,
    pub budget: i32,
    pub tools: &'static [&'static str],
    pub folder: PathBuf,
}

/// Loads the model if needed, then replies and runs tools until done.
pub fn reply(pool: &Pool, mut req: Request, cancel: &AtomicBool, tx: &Sender<Event>, wake: impl Fn()) {
    let send = |e| {
        let _ = tx.send(e);
        wake();
    };
    let mut run = || -> Result<(), String> {
        send(Event::Status("loading model".into()));
        let server = pool.load(&req.path, req.context, req.vision.clone(), false)?;
        if server.busy.swap(true, SeqCst) {
            return Err("Another chat is still using this model.".into());
        }
        let result = converse(&server, &mut req, cancel, &send);
        server.busy.store(false, SeqCst);
        result
    };
    let result = run();
    send(Event::Done(result));
}

fn has_picture(m: &Value) -> bool {
    m["content"].is_array()
}

fn converse(server: &Server, req: &mut Request, cancel: &AtomicBool, send: &dyn Fn(Event)) -> Result<(), String> {
    if req.vision.is_none() && req.messages.iter().any(has_picture) {
        return Err("This model has no vision file. Delete the picture message or install it.".into());
    }
    let mut total = 0;
    for _ in 0..tools::MAX_STEPS {
        let message = stream(server, req, cancel, &mut total, send)?;
        let calls = message["tool_calls"].as_array().cloned().unwrap_or_default();
        if calls.is_empty() && message["content"].as_str().unwrap_or("").is_empty() {
            return Ok(());
        }
        req.messages.push(message.clone());
        send(Event::Message(message));
        if calls.is_empty() {
            return Ok(());
        }
        let mut shot = None;
        for call in &calls {
            let name = call["function"]["name"].as_str().unwrap_or("");
            let args: Value = serde_json::from_str(call["function"]["arguments"].as_str().unwrap_or("{}")).unwrap_or_default();
            let result = if cancel.load(SeqCst) {
                "Stopped by the user.".to_string()
            } else if !req.tools.contains(&name) {
                "Tool not allowed.".into()
            } else if tools::needs_approval(name, req.tools) && !approved(name, &args, &req.folder, cancel, send) {
                "The user denied this action.".into()
            } else {
                send(Event::Status(format!("using {name}")));
                tools::run(name, &args, &req.folder, cancel, &mut shot)
            };
            let answer = json!({"role": "tool", "tool_call_id": call["id"], "content": result});
            req.messages.push(answer.clone());
            send(Event::Message(answer));
        }
        if cancel.load(SeqCst) {
            return Ok(());
        }
        if let Some(url) = shot {
            // keep only the newest screenshot to save context
            forget_screenshots(req.messages.iter_mut());
            let message = json!({"role": "user", "content": [
                {"type": "text", "text": "Screenshot:"}, {"type": "image_url", "image_url": {"url": url}}]});
            req.messages.push(message.clone());
            send(Event::Message(message));
        }
    }
    Err("Stopped: step limit reached.".into())
}

pub fn forget_screenshots<'a>(messages: impl Iterator<Item = &'a mut Value>) {
    for m in messages {
        if m["content"][0]["text"] == "Screenshot:" {
            m["content"] = "(older screenshot removed)".into();
        }
    }
}

fn approved(name: &str, args: &Value, folder: &Path, cancel: &AtomicBool, send: &dyn Fn(Event)) -> bool {
    let mut details = format!("Folder: {}", folder.display());
    for (key, value) in args.as_object().into_iter().flatten() {
        details += &format!("\n{key}: {}", value.as_str().map_or_else(|| value.to_string(), String::from));
    }
    let (tx, rx) = std::sync::mpsc::channel();
    send(Event::Status("waiting for you".into()));
    send(Event::Confirm(name.into(), details, tx));
    loop {
        match rx.recv_timeout(Duration::from_millis(200)) {
            Ok(answer) => return answer,
            Err(std::sync::mpsc::RecvTimeoutError::Timeout) if !cancel.load(SeqCst) => {}
            Err(_) => return false,
        }
    }
}

/// One model reply, shown live. Returns the message for the history.
fn stream(server: &Server, req: &Request, cancel: &AtomicBool, total: &mut u32, send: &dyn Fn(Event)) -> Result<Value, String> {
    send(Event::Status("thinking".into()));
    let allowed: Vec<Value> = req.tools.iter().filter(|t| **t != "see_screen" || req.vision.is_some()).map(|t| tools::schema(t)).collect();
    let body = json!({
        "messages": req.messages, "tools": allowed, "stream": true, "stream_options": {"include_usage": true}, "timings_per_token": true,
        "chat_template_kwargs": {"enable_thinking": req.think, "reasoning_effort": req.effort}, "thinking_budget_tokens": req.budget,
    });
    let agent = ureq::AgentBuilder::new().timeout_read(Duration::from_secs(1800)).build();
    let res = agent.post(&format!("{}/v1/chat/completions", server.url)).send_json(body).map_err(|e| match e {
        ureq::Error::Status(code, r) => format!("{code} {}", r.into_string().unwrap_or_default()),
        other => other.to_string(),
    })?;
    let mut content = String::new();
    let mut calls: Vec<(String, String, String)> = Vec::new(); // id, name, arguments
    for line in BufReader::new(res.into_reader()).lines() {
        if cancel.load(SeqCst) {
            break;
        }
        let line = line.map_err(|e| e.to_string())?;
        let Some(Ok(data)) = line.strip_prefix("data: ").map(serde_json::from_str::<Value>) else { continue };
        if let Some(e) = data["error"]["message"].as_str() {
            return Err(e.into());
        }
        for choice in data["choices"].as_array().into_iter().flatten() {
            *total += 1;
            send(Event::Tokens(*total));
            let delta = &choice["delta"];
            if let Some(piece) = delta["content"].as_str().filter(|p| !p.is_empty()) {
                content.push_str(piece);
                send(Event::Piece(piece.into()));
            }
            for part in delta["tool_calls"].as_array().into_iter().flatten() {
                let i = (part["index"].as_u64().unwrap_or(0) as usize).min(31);
                calls.resize(calls.len().max(i + 1), Default::default());
                if let Some(id) = part["id"].as_str() {
                    calls[i].0 = id.into();
                }
                calls[i].1 += part["function"]["name"].as_str().unwrap_or("");
                calls[i].2 += part["function"]["arguments"].as_str().unwrap_or("");
            }
        }
        let timed: u64 = ["cache_n", "prompt_n", "predicted_n"].iter().filter_map(|k| data["timings"][k].as_u64()).sum();
        let used = data["usage"]["total_tokens"].as_u64().unwrap_or(timed);
        if used > 0 {
            send(Event::Usage(used as u32, server.context.load(SeqCst)));
        }
    }
    let mut message = json!({"role": "assistant", "content": content});
    if !calls.is_empty() && !cancel.load(SeqCst) {
        message["tool_calls"] = calls.iter()
            .map(|(id, name, args)| json!({"id": id, "type": "function", "function": {"name": name, "arguments": args}}))
            .collect();
    }
    Ok(message)
}
