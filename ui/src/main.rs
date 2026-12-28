fn main() -> eframe::Result {
    let options = eframe::NativeOptions {
        viewport: eframe::egui::ViewportBuilder::default()
            .with_title("Knights Provider Setup")
            .with_inner_size([620.0, 540.0])
            .with_min_inner_size([520.0, 420.0]),
        ..Default::default()
    };
    eframe::run_native(
        "Knights Provider Setup",
        options,
        Box::new(|_| Ok(Box::new(knights_provider_ui::ProviderSetupApp::default()))),
    )
}
