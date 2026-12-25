//! Copies the look of the old Python window: grey background, white Windows buttons, Segoe UI.
use std::fs::File;
use std::io::{BufReader, Read};
use std::path::Path;
use std::sync::Arc;

use eframe::egui::{self, Button, Color32, CornerRadius, FontFamily, FontId, Stroke, TextStyle, Ui, Vec2};

pub const BORDER: Color32 = Color32::from_gray(173);
pub const HINT: Color32 = Color32::from_gray(165);
const BACKGROUND: Color32 = Color32::from_gray(240);
const MUTED: Color32 = Color32::from_gray(119);
const SMALL: f32 = 12.0; // text size of the Python buttons

pub fn bold(size: f32) -> FontId {
    FontId::new(size, FontFamily::Name("bold".into()))
}

pub fn style(ctx: &egui::Context) {
    ctx.set_theme(egui::Theme::Light);
    let mut fonts = egui::FontDefinitions::default();
    let fallback = fonts.families[&FontFamily::Proportional].clone();
    fonts.families.insert(FontFamily::Name("bold".into()), fallback);
    for (name, file, family) in [("segoe", "segoeui.ttf", FontFamily::Proportional), ("segoeb", "segoeuib.ttf", FontFamily::Name("bold".into()))] {
        if let Ok(bytes) = std::fs::read(format!("C:\\Windows\\Fonts\\{file}")) {
            fonts.font_data.insert(name.into(), Arc::new(egui::FontData::from_owned(bytes)));
            fonts.families.entry(family).or_default().insert(0, name.into());
        }
    }
    ctx.set_fonts(fonts);
    ctx.all_styles_mut(|s| {
        for (kind, size) in [(TextStyle::Body, 15.0), (TextStyle::Button, 14.0), (TextStyle::Small, 12.0)] {
            s.text_styles.insert(kind, FontId::proportional(size));
        }
        let v = &mut s.visuals;
        v.panel_fill = BACKGROUND;
        v.window_fill = BACKGROUND;
        v.extreme_bg_color = Color32::WHITE;
        v.weak_text_color = Some(MUTED);
        v.widgets.noninteractive.fg_stroke.color = Color32::from_gray(20);
        // white, blue on hover, darker blue when pressed
        for (w, fill, border) in [
            (&mut v.widgets.inactive, Color32::from_gray(253), Color32::from_gray(208)),
            (&mut v.widgets.hovered, Color32::from_rgb(224, 238, 249), Color32::from_rgb(0, 120, 212)),
            (&mut v.widgets.active, Color32::from_rgb(204, 228, 247), Color32::from_rgb(0, 84, 153)),
            (&mut v.widgets.open, Color32::from_rgb(204, 228, 247), Color32::from_rgb(0, 84, 153)),
        ] {
            w.weak_bg_fill = fill;
            w.bg_fill = fill;
            w.bg_stroke = Stroke::new(1.0_f32, border);
            w.fg_stroke.color = Color32::BLACK;
            w.corner_radius = CornerRadius::same(4);
            w.expansion = 0.0;
        }
    });
}

/// The smaller Python text and button height, for one part of the window.
pub fn python_sizes(ui: &mut Ui) {
    let s = ui.style_mut();
    for kind in [TextStyle::Body, TextStyle::Button] {
        s.text_styles.insert(kind, FontId::proportional(SMALL));
    }
    s.spacing.interact_size.y = 22.0;
    s.spacing.button_padding = Vec2::new(8.0, 2.0);
}

/// A button that stays blue while its mode is selected.
pub fn mode_button(text: &str, selected: bool) -> Button<'_> {
    let button = Button::new(text).min_size(Vec2::new(86.0, 26.0));
    if selected {
        button.fill(Color32::from_rgb(204, 228, 247)).stroke(Stroke::new(1.0_f32, Color32::from_rgb(0, 95, 184)))
    } else {
        button
    }
}

/// Plain grey context bar.
pub fn meter(ui: &mut Ui, fraction: f32) {
    let (rect, _) = ui.allocate_exact_size(Vec2::new(220.0, 20.0), egui::Sense::hover());
    ui.painter().rect_filled(rect, 0, Color32::from_gray(230));
    let mut filled = rect;
    filled.set_width(rect.width() * fraction.clamp(0.0, 1.0));
    ui.painter().rect_filled(filled, 0, Color32::from_gray(150));
    ui.painter().rect_stroke(rect, 0, Stroke::new(1.0_f32, Color32::from_gray(188)), egui::StrokeKind::Inside);
}

/// 32768 -> "32,768"
pub fn commas(n: u32) -> String {
    let digits = n.to_string();
    let mut out = String::new();
    for (i, c) in digits.chars().enumerate() {
        if i > 0 && (digits.len() - i) % 3 == 0 {
            out.push(',');
        }
        out.push(c);
    }
    out
}

/// Opens a real Windows window; returns true once its X is pressed.
pub fn os_window(ctx: &egui::Context, title: &str, size: [f32; 2], add: impl FnOnce(&mut Ui)) -> bool {
    let builder = egui::ViewportBuilder::default().with_title(title).with_inner_size(size);
    let mut add = Some(add);
    // bring a newly opened window in front of the main one
    let (id, now) = (egui::Id::new(("window", title)), ctx.cumulative_frame_nr());
    let (opened, seen) = ctx.data(|d| d.get_temp::<(u64, u64)>(id)).unwrap_or((now, now));
    let opened = if now > seen + 1 { now } else { opened };
    ctx.data_mut(|d| d.insert_temp(id, (opened, now)));
    ctx.show_viewport_immediate(egui::ViewportId::from_hash_of(title), builder, |ui, _| {
        egui::CentralPanel::default().show_inside(ui, |ui| {
            python_sizes(ui);
            if let Some(add) = add.take() {
                add(ui);
            }
        });
        if now < opened + 3 {
            ui.ctx().send_viewport_cmd(egui::ViewportCommand::Focus);
        }
        ui.input(|i| i.viewport().close_requested())
    })
}

/// The most tokens a model supports, read from its .gguf header.
pub fn max_context(path: &Path) -> Option<u32> {
    let mut file = BufReader::new(File::open(path).ok()?);
    let mut magic = [0; 4];
    file.read_exact(&mut magic).ok()?;
    if &magic != b"GGUF" {
        return None;
    }
    number(&mut file, 4)?; // version
    number(&mut file, 8)?; // tensor count
    for _ in 0..number(&mut file, 8)? {
        let length = number(&mut file, 8)?;
        let mut key = vec![0; usize::try_from(length).ok().filter(|n| *n < 1000)?];
        file.read_exact(&mut key).ok()?;
        let kind = number(&mut file, 4)?;
        if key.ends_with(b".context_length") {
            return u32::try_from(number(&mut file, width(kind)?)?).ok();
        }
        skip(&mut file, kind)?;
    }
    None
}

fn number(file: &mut BufReader<File>, bytes: usize) -> Option<u64> {
    let mut all = [0; 8];
    file.read_exact(&mut all[..bytes]).ok()?;
    Some(u64::from_le_bytes(all))
}

fn width(kind: u64) -> Option<usize> {
    match kind {
        0 | 1 | 7 => Some(1),
        2 | 3 => Some(2),
        4..=6 => Some(4),
        10..=12 => Some(8),
        _ => None,
    }
}

fn skip(file: &mut BufReader<File>, kind: u64) -> Option<()> {
    match kind {
        8 => {
            let length = number(file, 8)?;
            file.seek_relative(i64::try_from(length).ok()?).ok()
        }
        9 => {
            let inner = number(file, 4)?;
            let count = number(file, 8)?;
            if let Some(size) = width(inner) {
                file.seek_relative(i64::try_from(count.checked_mul(size as u64)?).ok()?).ok()
            } else {
                (0..count).try_for_each(|_| skip(file, inner))
            }
        }
        _ => file.seek_relative(width(kind)? as i64).ok(),
    }
}

/// Drop-down list that looks like the Python one.
pub fn dropdown(ui: &mut Ui, selected: &mut usize, names: &[&str]) {
    let (rect, response) = ui.allocate_exact_size(Vec2::new(88.0, 22.0), egui::Sense::click());
    let open = egui::Popup::is_id_open(ui.ctx(), egui::Popup::default_response_id(&response));
    let border = if response.hovered() || open { Color32::from_rgb(0, 120, 212) } else { Color32::from_gray(122) };
    let font = FontId::proportional(SMALL);
    let painter = ui.painter();
    painter.rect_filled(rect, 2, Color32::WHITE);
    painter.rect_stroke(rect, 2, Stroke::new(1.0_f32, border), egui::StrokeKind::Inside);
    painter.text(rect.left_center() + Vec2::new(5.0, 0.0), egui::Align2::LEFT_CENTER, names[*selected], font.clone(), Color32::BLACK);
    // thin chevron
    let tip = rect.right_center() + Vec2::new(-10.0, 2.0);
    let line = Stroke::new(1.0_f32, Color32::from_gray(60));
    painter.line_segment([tip + Vec2::new(-4.0, -4.0), tip], line);
    painter.line_segment([tip, tip + Vec2::new(4.0, -4.0)], line);

    let frame = egui::Frame::new().fill(Color32::WHITE).stroke(Stroke::new(1.0_f32, Color32::BLACK)).inner_margin(0);
    egui::Popup::menu(&response).align(egui::RectAlign::TOP_START).gap(0.0).width(rect.width() - 2.0).frame(frame).show(|ui| {
        ui.spacing_mut().item_spacing.y = 0.0;
        let size = Vec2::new(rect.width() - 2.0, 18.0);
        let list = egui::Rect::from_min_size(ui.cursor().min, Vec2::new(size.x, size.y * names.len() as f32));
        let pointing = ui.rect_contains_pointer(list);
        for (i, name) in names.iter().enumerate() {
            let (row, item) = ui.allocate_exact_size(size, egui::Sense::click());
            // blue follows the mouse, otherwise marks the current choice
            let lit = if pointing { item.hovered() } else { i == *selected };
            if lit {
                ui.painter().rect_filled(row, 0, Color32::from_rgb(0, 120, 215));
            }
            let color = if lit { Color32::WHITE } else { Color32::BLACK };
            ui.painter().text(row.left_center() + Vec2::new(4.0, 0.0), egui::Align2::LEFT_CENTER, name, font.clone(), color);
            if item.clicked() {
                *selected = i;
            }
        }
    });
}
