use eframe::egui;
use serde_json::Value;
use std::ffi::OsString;
use std::io::{Read, Write};
use std::process::{Command, Stdio};
use std::sync::Arc;
use std::sync::mpsc::{self, Receiver};
use std::thread;
use std::time::{Duration, Instant};
use zeroize::Zeroize;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ProviderChoice {
    Anthropic,
    OpenAi,
    Google,
    OpenRouter,
    Custom,
}

impl ProviderChoice {
    pub const ALL: [Self; 5] = [
        Self::Anthropic,
        Self::OpenAi,
        Self::Google,
        Self::OpenRouter,
        Self::Custom,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::Anthropic => "Anthropic",
            Self::OpenAi => "OpenAI",
            Self::Google => "Google",
            Self::OpenRouter => "OpenRouter",
            Self::Custom => "Custom",
        }
    }

    pub fn adapter(self) -> &'static str {
        match self {
            Self::Anthropic => "anthropic_messages",
            Self::OpenAi => "openai_responses",
            Self::Google | Self::OpenRouter | Self::Custom => "openai_compatible",
        }
    }

    pub fn provider_id(self) -> &'static str {
        match self {
            Self::Anthropic => "anthropic",
            Self::OpenAi => "openai",
            Self::Google => "google",
            Self::OpenRouter => "openrouter",
            Self::Custom => "custom",
        }
    }

    pub fn default_url(self) -> &'static str {
        match self {
            Self::Anthropic => "https://api.anthropic.com/v1/messages",
            Self::OpenAi => "https://api.openai.com/v1/responses",
            Self::Google => {
                "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions"
            }
            Self::OpenRouter => "https://openrouter.ai/api/v1/chat/completions",
            Self::Custom => "",
        }
    }
}

pub trait ConfigApi: Send + Sync + 'static {
    fn models(
        &self,
        provider: ProviderChoice,
        base_url: &str,
        api_key: &str,
    ) -> Result<Vec<String>, String>;
    fn test(
        &self,
        provider: ProviderChoice,
        base_url: &str,
        model: &str,
        api_key: &str,
    ) -> Result<(), String>;
    fn save(
        &self,
        provider: ProviderChoice,
        base_url: &str,
        model: &str,
        api_key: &str,
    ) -> Result<(), String>;
}

#[derive(Clone)]
pub struct KnightsConfig {
    executable: OsString,
    timeout: Duration,
}

impl Default for KnightsConfig {
    fn default() -> Self {
        Self::new("knights")
    }
}

impl KnightsConfig {
    pub fn new(executable: impl Into<OsString>) -> Self {
        Self {
            executable: executable.into(),
            timeout: Duration::from_secs(90),
        }
    }

    fn request(&self, args: &[String], api_key: &str) -> Result<Value, String> {
        let mut child = Command::new(&self.executable)
            .arg("config")
            .args(args)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .map_err(|_| {
                "Could not start `knights config`. Install Knights and ensure `knights` is on PATH."
                    .to_owned()
            })?;

        if let Some(mut stdin) = child.stdin.take() {
            if stdin.write_all(api_key.as_bytes()).is_err() {
                let _ = child.kill();
                let _ = child.wait();
                return Err("Could not send the provider key to `knights config`.".to_owned());
            }
        }

        let Some(mut stdout) = child.stdout.take() else {
            let _ = child.kill();
            let _ = child.wait();
            return Err("Could not read the response from `knights config`.".to_owned());
        };
        let output_thread = thread::spawn(move || {
            let mut bytes = Vec::new();
            stdout.read_to_end(&mut bytes).map(|_| bytes)
        });

        let deadline = Instant::now() + self.timeout;
        let status = loop {
            match child.try_wait() {
                Ok(Some(status)) => break status,
                Ok(None) if Instant::now() < deadline => thread::sleep(Duration::from_millis(25)),
                Ok(None) => {
                    let _ = child.kill();
                    let _ = child.wait();
                    let _ = output_thread.join();
                    return Err(
                        "`knights config` timed out. Check the provider URL and try again."
                            .to_owned(),
                    );
                }
                Err(_) => {
                    let _ = child.kill();
                    let _ = child.wait();
                    let _ = output_thread.join();
                    return Err("Could not read the response from `knights config`.".to_owned());
                }
            }
        };
        let bytes = output_thread
            .join()
            .ok()
            .and_then(Result::ok)
            .ok_or_else(|| "Could not read the response from `knights config`.".to_owned())?;
        let response: Value = serde_json::from_slice(&bytes)
            .map_err(|_| "`knights config` returned an invalid JSON response.".to_owned())?;
        if response.get("ok").and_then(Value::as_bool) != Some(true) || !status.success() {
            let message = response
                .get("error")
                .and_then(Value::as_str)
                .unwrap_or("Provider configuration command failed.");
            return Err(redact_key(message, api_key));
        }
        Ok(response)
    }

    fn provider_args(provider: ProviderChoice, base_url: &str) -> Vec<String> {
        vec![
            "--provider".into(),
            provider.adapter().into(),
            "--base-url".into(),
            base_url.into(),
        ]
    }

    fn models_args(provider: ProviderChoice, base_url: &str) -> Vec<String> {
        let mut args = vec!["models".into()];
        args.extend(Self::provider_args(provider, base_url));
        args
    }

    fn test_args(provider: ProviderChoice, base_url: &str, model: &str) -> Vec<String> {
        let mut args = vec!["test".into()];
        args.extend(Self::provider_args(provider, base_url));
        args.extend(["--model".into(), model.into()]);
        args
    }

    fn save_args(provider: ProviderChoice, base_url: &str, model: &str) -> Vec<String> {
        let args = vec![
            "add".into(),
            "--id".into(),
            provider.provider_id().into(),
            "--provider".into(),
            provider.adapter().into(),
            "--base-url".into(),
            base_url.into(),
            "--model".into(),
            model.into(),
            "--name".into(),
            provider.label().into(),
        ];
        args
    }
}

impl ConfigApi for KnightsConfig {
    fn models(
        &self,
        provider: ProviderChoice,
        base_url: &str,
        api_key: &str,
    ) -> Result<Vec<String>, String> {
        let response = self.request(&Self::models_args(provider, base_url), api_key)?;
        response
            .get("models")
            .and_then(Value::as_array)
            .map(|items| {
                items
                    .iter()
                    .filter_map(Value::as_str)
                    .map(|model| redact_key(model, api_key))
                    .collect()
            })
            .ok_or_else(|| "`knights config` did not return a model list.".to_owned())
    }

    fn test(
        &self,
        provider: ProviderChoice,
        base_url: &str,
        model: &str,
        api_key: &str,
    ) -> Result<(), String> {
        self.request(&Self::test_args(provider, base_url, model), api_key)?;
        Ok(())
    }

    fn save(
        &self,
        provider: ProviderChoice,
        base_url: &str,
        model: &str,
        api_key: &str,
    ) -> Result<(), String> {
        self.request(&Self::save_args(provider, base_url, model), api_key)?;
        Ok(())
    }
}

fn redact_key(message: &str, api_key: &str) -> String {
    if api_key.is_empty() {
        message.to_owned()
    } else {
        message.replace(api_key, "[hidden]")
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum OperationKind {
    Models,
    Test,
    Save,
}

#[derive(Clone)]
struct Request {
    kind: OperationKind,
    provider: ProviderChoice,
    base_url: String,
    model: String,
    api_key: String,
}

enum Payload {
    Models(Vec<String>),
    Complete,
}

struct JobResult {
    kind: OperationKind,
    result: Result<Payload, String>,
}

fn start_worker(api: Arc<dyn ConfigApi>, mut request: Request) -> Receiver<JobResult> {
    let (sender, receiver) = mpsc::channel();
    thread::spawn(move || {
        let result =
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| match request.kind {
                OperationKind::Models => api
                    .models(request.provider, &request.base_url, &request.api_key)
                    .map(Payload::Models),
                OperationKind::Test => api
                    .test(
                        request.provider,
                        &request.base_url,
                        &request.model,
                        &request.api_key,
                    )
                    .map(|_| Payload::Complete),
                OperationKind::Save => api
                    .save(
                        request.provider,
                        &request.base_url,
                        &request.model,
                        &request.api_key,
                    )
                    .map(|_| Payload::Complete),
            }))
            .unwrap_or_else(|_| Err("Provider setup failed unexpectedly. Try again.".to_owned()));
        request.api_key.zeroize();
        let _ = sender.send(JobResult {
            kind: request.kind,
            result,
        });
    });
    receiver
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Screen {
    Provider,
    Connection,
    Model,
    Review,
    Saved,
}

pub struct ProviderSetupApp {
    api: Arc<dyn ConfigApi>,
    screen: Screen,
    provider: Option<ProviderChoice>,
    base_url: String,
    api_key: String,
    model: String,
    models: Vec<String>,
    busy: bool,
    receiver: Option<Receiver<JobResult>>,
    error: Option<String>,
    status: Option<String>,
    tested: bool,
    tested_url: String,
    tested_model: String,
}

impl Default for ProviderSetupApp {
    fn default() -> Self {
        Self::with_api(Arc::new(KnightsConfig::default()))
    }
}

impl ProviderSetupApp {
    pub fn with_api(api: Arc<dyn ConfigApi>) -> Self {
        Self {
            api,
            screen: Screen::Provider,
            provider: None,
            base_url: String::new(),
            api_key: String::new(),
            model: String::new(),
            models: Vec::new(),
            busy: false,
            receiver: None,
            error: None,
            status: None,
            tested: false,
            tested_url: String::new(),
            tested_model: String::new(),
        }
    }

    fn begin(&mut self, kind: OperationKind) {
        let Some(provider) = self.provider else {
            self.error = Some("Choose a provider first.".to_owned());
            return;
        };
        if self.base_url.trim().is_empty() {
            self.error = Some("Enter the provider URL.".to_owned());
            return;
        }
        if kind != OperationKind::Models && self.model.trim().is_empty() {
            self.error = Some("Enter or select a model ID.".to_owned());
            return;
        }
        self.error = None;
        self.status = None;
        self.busy = true;
        self.receiver = Some(start_worker(
            Arc::clone(&self.api),
            Request {
                kind,
                provider,
                base_url: self.base_url.trim().to_owned(),
                model: self.model.trim().to_owned(),
                api_key: self.api_key.clone(),
            },
        ));
    }

    fn receive_result(&mut self) {
        let result = self.receiver.as_ref().and_then(|rx| rx.try_recv().ok());
        let Some(result) = result else { return };
        self.receiver = None;
        self.busy = false;
        match result.result {
            Ok(Payload::Models(models)) => {
                self.models = models;
                self.screen = Screen::Model;
                self.status = Some(if self.models.is_empty() {
                    "No models were returned. Enter a model ID manually.".to_owned()
                } else {
                    format!("Loaded {} model(s).", self.models.len())
                });
            }
            Ok(Payload::Complete) => match result.kind {
                OperationKind::Test => {
                    self.tested = true;
                    self.tested_url = self.base_url.trim().to_owned();
                    self.tested_model = self.model.trim().to_owned();
                    self.status = Some("Connection test passed.".to_owned());
                }
                OperationKind::Save => {
                    self.api_key.zeroize();
                    self.screen = Screen::Saved;
                    self.status = Some("Provider saved in the OS keychain.".to_owned());
                }
                OperationKind::Models => {}
            },
            Err(message) => self.error = Some(message),
        }
    }

    fn select_provider(&mut self, provider: ProviderChoice) {
        if self.provider != Some(provider) {
            self.api_key.zeroize();
            self.provider = Some(provider);
            self.base_url = provider.default_url().to_owned();
            self.model.clear();
            self.models.clear();
            self.tested = false;
            self.tested_url.clear();
            self.tested_model.clear();
            self.error = None;
            self.status = None;
        }
    }

    fn reset(&mut self) {
        self.api_key.zeroize();
        self.provider = None;
        self.base_url.clear();
        self.model.clear();
        self.models.clear();
        self.screen = Screen::Provider;
        self.error = None;
        self.status = None;
        self.tested = false;
        self.tested_url.clear();
        self.tested_model.clear();
    }

    fn step_label(&self) -> &'static str {
        match self.screen {
            Screen::Provider => "1 / 4 · Provider",
            Screen::Connection => "2 / 4 · Connection",
            Screen::Model => "3 / 4 · Model",
            Screen::Review | Screen::Saved => "4 / 4 · Save",
        }
    }

    fn render_provider(&mut self, ui: &mut egui::Ui) {
        ui.heading("Choose a provider");
        ui.label("Pick a provider or compatible service to configure.");
        ui.add_space(12.0);
        for provider in ProviderChoice::ALL {
            let selected = self.provider == Some(provider);
            if ui
                .selectable_label(selected, format!("{}  ›", provider.label()))
                .clicked()
            {
                self.select_provider(provider);
            }
        }
        ui.add_space(16.0);
        if ui
            .add_enabled(self.provider.is_some(), egui::Button::new("Continue"))
            .clicked()
        {
            self.screen = Screen::Connection;
        }
    }

    fn render_connection(&mut self, ui: &mut egui::Ui) {
        ui.heading("Connection details");
        if let Some(provider) = self.provider {
            ui.label(format!("Provider: {}", provider.label()));
        }
        ui.add_space(10.0);
        ui.label("Base URL");
        let url_changed = ui
            .add_enabled(
                !self.busy,
                egui::TextEdit::singleline(&mut self.base_url).desired_width(f32::INFINITY),
            )
            .changed();
        ui.add_space(8.0);
        ui.label("API key (optional for local no-auth providers)");
        let key_changed = ui
            .add_enabled(
                !self.busy,
                egui::TextEdit::singleline(&mut self.api_key)
                    .password(true)
                    .desired_width(f32::INFINITY),
            )
            .changed();
        if url_changed || key_changed {
            self.tested = false;
            self.status = None;
            self.models.clear();
            self.model.clear();
        }
        ui.add_space(8.0);
        ui.small("The key is sent to `knights config` over stdin. It is never put in command arguments or a project file.");
        ui.add_space(12.0);
        ui.horizontal(|ui| {
            if ui
                .add_enabled(!self.busy, egui::Button::new("Back"))
                .clicked()
            {
                self.screen = Screen::Provider;
            }
            if ui
                .add_enabled(!self.busy, egui::Button::new("Load models"))
                .clicked()
            {
                self.begin(OperationKind::Models);
            }
        });
    }

    fn render_model(&mut self, ui: &mut egui::Ui) {
        ui.heading("Choose a model");
        if !self.models.is_empty() {
            ui.add_enabled_ui(!self.busy, |ui| {
                egui::ComboBox::from_id_salt("provider-model-picker")
                    .selected_text(if self.model.is_empty() {
                        "Select a model".to_owned()
                    } else {
                        self.model.clone()
                    })
                    .show_ui(ui, |ui| {
                        for model in &self.models {
                            ui.selectable_value(&mut self.model, model.clone(), model);
                        }
                    });
            });
        }
        ui.add_space(8.0);
        ui.label("Model ID");
        let model_changed = ui
            .add_enabled(
                !self.busy,
                egui::TextEdit::singleline(&mut self.model).desired_width(f32::INFINITY),
            )
            .changed();
        if model_changed {
            self.tested = false;
        }
        ui.add_space(12.0);
        ui.horizontal(|ui| {
            if ui
                .add_enabled(!self.busy, egui::Button::new("Back"))
                .clicked()
            {
                self.screen = Screen::Connection;
            }
            if ui
                .add_enabled(!self.busy, egui::Button::new("Test connection"))
                .clicked()
            {
                self.tested = false;
                self.begin(OperationKind::Test);
            }
            if ui
                .add_enabled(!self.busy, egui::Button::new("Review"))
                .clicked()
            {
                if self.model.trim().is_empty() {
                    self.error = Some("Enter or select a model ID.".to_owned());
                } else {
                    self.screen = Screen::Review;
                    self.error = None;
                }
            }
        });
    }

    fn render_review(&mut self, ui: &mut egui::Ui) {
        ui.heading("Review provider settings");
        if let Some(provider) = self.provider {
            ui.label(format!("Provider: {}", provider.label()));
        }
        ui.label(format!("URL: {}", self.base_url));
        ui.label(format!("Model: {}", self.model));
        ui.label("API key: ••••••••");
        ui.add_space(12.0);
        if !self.tested
            || self.tested_url != self.base_url.trim()
            || self.tested_model != self.model.trim()
        {
            ui.small("Connection has not passed a test. You can still save these settings.");
        } else {
            ui.colored_label(
                egui::Color32::from_rgb(60, 150, 90),
                "Connection test passed.",
            );
        }
        ui.add_space(12.0);
        ui.horizontal(|ui| {
            if ui
                .add_enabled(!self.busy, egui::Button::new("Back"))
                .clicked()
            {
                self.screen = Screen::Model;
            }
            if ui
                .add_enabled(!self.busy, egui::Button::new("Save provider"))
                .clicked()
            {
                self.begin(OperationKind::Save);
            }
        });
    }

    fn render_saved(&mut self, ui: &mut egui::Ui) {
        ui.heading("Provider saved");
        ui.label("The key is stored in the OS keychain and bound to this base URL.");
        ui.add_space(16.0);
        if ui.button("Configure another provider").clicked() {
            self.reset();
        }
    }
}

impl Drop for ProviderSetupApp {
    fn drop(&mut self) {
        self.api_key.zeroize();
    }
}

impl eframe::App for ProviderSetupApp {
    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        let ctx = ui.ctx().clone();
        self.receive_result();
        ui.horizontal(|ui| {
            ui.heading("Knights · Provider Setup");
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                ui.small(self.step_label());
            });
        });
        ui.separator();
        match self.screen {
            Screen::Provider => self.render_provider(ui),
            Screen::Connection => self.render_connection(ui),
            Screen::Model => self.render_model(ui),
            Screen::Review => self.render_review(ui),
            Screen::Saved => self.render_saved(ui),
        }
        if self.busy {
            ui.add_space(12.0);
            ui.horizontal(|ui| {
                ui.spinner();
                ui.label("Waiting for `knights config`…");
            });
        }
        if let Some(message) = &self.status {
            ui.add_space(10.0);
            ui.colored_label(egui::Color32::from_rgb(60, 150, 90), message);
        }
        if let Some(message) = &self.error {
            ui.add_space(10.0);
            ui.colored_label(egui::Color32::from_rgb(190, 55, 55), message);
        }
        if self.busy {
            ctx.request_repaint_after(Duration::from_millis(60));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::mpsc::Sender;
    use std::sync::{Condvar, Mutex};

    #[test]
    fn provider_choices_map_to_config_adapters_and_endpoints() {
        assert_eq!(ProviderChoice::Anthropic.adapter(), "anthropic_messages");
        assert_eq!(ProviderChoice::OpenAi.adapter(), "openai_responses");
        assert_eq!(ProviderChoice::Google.adapter(), "openai_compatible");
        assert_eq!(ProviderChoice::OpenRouter.adapter(), "openai_compatible");
        assert_eq!(ProviderChoice::Custom.adapter(), "openai_compatible");
        assert!(
            ProviderChoice::Google
                .default_url()
                .contains("generativelanguage.googleapis.com")
        );
        assert!(
            ProviderChoice::OpenRouter
                .default_url()
                .contains("openrouter.ai")
        );
        assert_eq!(ProviderChoice::Custom.default_url(), "");
    }

    #[test]
    fn config_command_arguments_never_contain_the_key() {
        let secret = "test-only-secret";
        for args in [
            KnightsConfig::models_args(ProviderChoice::Google, "https://gateway.example/v1"),
            KnightsConfig::test_args(ProviderChoice::Google, "https://gateway.example/v1", "m1"),
            KnightsConfig::save_args(ProviderChoice::Google, "https://gateway.example/v1", "m1"),
        ] {
            assert!(!args.iter().any(|arg| arg.contains(secret)));
            assert!(!args.iter().any(|arg| arg == "--api-key"));
        }
    }

    #[test]
    fn provider_errors_cannot_echo_the_key() {
        let raw = br#"{"ok":false,"error":"bad credential test-only-secret"}"#;
        let response: Value = serde_json::from_slice(raw).expect("fixture is JSON");
        let key = "test-only-secret";
        let message = redact_key(response["error"].as_str().unwrap(), key);
        assert_eq!(message, "bad credential [hidden]");
        assert!(!message.contains(key));
    }

    struct BlockingApi {
        started: Sender<()>,
        gate: Arc<(Mutex<bool>, Condvar)>,
    }

    impl ConfigApi for BlockingApi {
        fn models(
            &self,
            _provider: ProviderChoice,
            _base_url: &str,
            _api_key: &str,
        ) -> Result<Vec<String>, String> {
            let _ = self.started.send(());
            let (lock, wake) = &*self.gate;
            let mut released = lock.lock().unwrap();
            while !*released {
                released = wake.wait(released).unwrap();
            }
            Ok(vec!["m1".to_owned()])
        }

        fn test(
            &self,
            _provider: ProviderChoice,
            _base_url: &str,
            _model: &str,
            _api_key: &str,
        ) -> Result<(), String> {
            Ok(())
        }

        fn save(
            &self,
            _provider: ProviderChoice,
            _base_url: &str,
            _model: &str,
            _api_key: &str,
        ) -> Result<(), String> {
            Ok(())
        }
    }

    #[test]
    fn provider_work_runs_off_the_ui_thread_and_returns_a_result() {
        let (started_tx, started_rx) = mpsc::channel();
        let gate = Arc::new((Mutex::new(false), Condvar::new()));
        let api = Arc::new(BlockingApi {
            started: started_tx,
            gate: Arc::clone(&gate),
        });
        let began = Instant::now();
        let receiver = start_worker(
            api,
            Request {
                kind: OperationKind::Models,
                provider: ProviderChoice::OpenRouter,
                base_url: "https://openrouter.ai/api/v1/chat/completions".to_owned(),
                model: String::new(),
                api_key: "temporary-test-key".to_owned(),
            },
        );
        assert!(began.elapsed() < Duration::from_millis(500));
        started_rx.recv_timeout(Duration::from_secs(1)).unwrap();
        assert!(receiver.try_recv().is_err());
        {
            let (lock, wake) = &*gate;
            *lock.lock().unwrap() = true;
            wake.notify_one();
        }
        let result = receiver.recv_timeout(Duration::from_secs(1)).unwrap();
        assert!(matches!(result.result, Ok(Payload::Models(models)) if models == ["m1"]));
    }

    struct PanickingApi;

    impl ConfigApi for PanickingApi {
        fn models(
            &self,
            _provider: ProviderChoice,
            _base_url: &str,
            _api_key: &str,
        ) -> Result<Vec<String>, String> {
            panic!("test worker panic");
        }

        fn test(
            &self,
            _provider: ProviderChoice,
            _base_url: &str,
            _model: &str,
            _api_key: &str,
        ) -> Result<(), String> {
            Ok(())
        }

        fn save(
            &self,
            _provider: ProviderChoice,
            _base_url: &str,
            _model: &str,
            _api_key: &str,
        ) -> Result<(), String> {
            Ok(())
        }
    }

    #[test]
    fn worker_panics_return_a_clear_error_instead_of_staying_busy() {
        let receiver = start_worker(
            Arc::new(PanickingApi),
            Request {
                kind: OperationKind::Models,
                provider: ProviderChoice::Custom,
                base_url: "https://gateway.example/v1".to_owned(),
                model: String::new(),
                api_key: String::new(),
            },
        );
        let result = receiver.recv_timeout(Duration::from_secs(1)).unwrap();
        assert!(matches!(result.result, Err(message) if message.contains("Try again")));
    }
}
