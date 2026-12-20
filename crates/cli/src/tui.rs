use std::io::{self, Write};
use std::time::Duration;

use anyhow::Result;
use crossterm::event::{self, Event, KeyCode, KeyEventKind, KeyModifiers};
use crossterm::execute;
use crossterm::terminal::{
    disable_raw_mode, enable_raw_mode, EnterAlternateScreen, LeaveAlternateScreen,
};
use ratatui::backend::{Backend, CrosstermBackend};
use ratatui::layout::{Constraint, Direction, Layout, Rect};
use ratatui::style::{Color, Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{
    Block, Borders, Cell, Gauge, List, ListItem, ListState, Paragraph, Row, Table, TableState,
    Tabs, Wrap,
};
use ratatui::{Frame, Terminal};
use what_llm_core::catalog::{Catalog, CatalogSource, Modality, UseCase};
use what_llm_core::commands::{generate_commands, GeneratedCommands, RuntimeFilter};
use what_llm_core::fit::{
    evaluate_stack, recommend_models, FitAssessment, FitOptions, FitTier, KvCacheType,
    StackEvaluation, StackVerdict,
};
use what_llm_core::hardware::HardwareProfile;

use crate::ui::format_gib;

const CONTEXT_STEPS: &[u32] = &[4096, 8192, 16384, 32768, 65536, 131072];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ActiveTab {
    Models,
    Stack,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TaskPreset {
    AllLlms,
    Coding,
    Reasoning,
    General,
    Vision,
    Embedding,
    Stt,
    Image,
}

impl TaskPreset {
    const ALL: &'static [TaskPreset] = &[
        TaskPreset::AllLlms,
        TaskPreset::Coding,
        TaskPreset::Reasoning,
        TaskPreset::General,
        TaskPreset::Vision,
        TaskPreset::Embedding,
        TaskPreset::Stt,
        TaskPreset::Image,
    ];

    fn label(self) -> &'static str {
        match self {
            TaskPreset::AllLlms => "All LLMs",
            TaskPreset::Coding => "Coding",
            TaskPreset::Reasoning => "Reasoning",
            TaskPreset::General => "General",
            TaskPreset::Vision => "Vision",
            TaskPreset::Embedding => "Embedding",
            TaskPreset::Stt => "STT",
            TaskPreset::Image => "Image",
        }
    }

    fn next(self) -> Self {
        let idx = Self::ALL.iter().position(|&p| p == self).unwrap_or(0);
        Self::ALL[(idx + 1) % Self::ALL.len()]
    }

    fn to_filters(self) -> (Option<UseCase>, Option<Modality>) {
        match self {
            TaskPreset::AllLlms => (None, None),
            TaskPreset::Coding => (Some(UseCase::Coding), None),
            TaskPreset::Reasoning => (Some(UseCase::Reasoning), None),
            TaskPreset::General => (Some(UseCase::General), None),
            TaskPreset::Vision => (Some(UseCase::Vision), Some(Modality::Vision)),
            TaskPreset::Embedding => (Some(UseCase::Embedding), Some(Modality::Embedding)),
            TaskPreset::Stt => (Some(UseCase::Stt), Some(Modality::AudioStt)),
            TaskPreset::Image => (Some(UseCase::ImageGen), Some(Modality::ImageGen)),
        }
    }

    fn from_initial(task: Option<UseCase>, modality: Option<Modality>) -> Self {
        match (task, modality) {
            (Some(UseCase::Coding), _) | (Some(UseCase::Agentic), _) => TaskPreset::Coding,
            (Some(UseCase::Reasoning), _) => TaskPreset::Reasoning,
            (Some(UseCase::General), _) | (Some(UseCase::FastChat), _) => TaskPreset::General,
            (Some(UseCase::Vision), _) | (_, Some(Modality::Vision)) => TaskPreset::Vision,
            (Some(UseCase::Embedding), _) | (_, Some(Modality::Embedding)) => TaskPreset::Embedding,
            (Some(UseCase::Stt), _) | (_, Some(Modality::AudioStt)) => TaskPreset::Stt,
            (Some(UseCase::ImageGen), _) | (_, Some(Modality::ImageGen)) => TaskPreset::Image,
            _ => TaskPreset::AllLlms,
        }
    }
}

#[derive(Debug, Clone)]
struct StackToggle {
    role: UseCase,
    label: &'static str,
    enabled: bool,
}

pub struct TuiInitialConfig {
    pub context_length: u32,
    pub task: Option<UseCase>,
    pub modality: Option<Modality>,
    pub kv_cache: Option<KvCacheType>,
    pub runtime: RuntimeFilter,
    pub allow_slow: bool,
    pub all_quants: bool,
    pub initial_stack: Option<Vec<UseCase>>,
}

pub struct TuiApp {
    catalog: Catalog,
    catalog_source: CatalogSource,
    hw: HardwareProfile,
    active_tab: ActiveTab,
    task_preset: TaskPreset,
    context_idx: usize,
    kv_cache: Option<KvCacheType>,
    runtime: RuntimeFilter,
    allow_slow: bool,
    all_quants: bool,
    recommendations: Vec<FitAssessment>,
    table_state: TableState,
    stack_toggles: Vec<StackToggle>,
    stack_list_state: ListState,
    stack_eval: StackEvaluation,
    status_message: Option<String>,
    exit_print_output: Option<String>,
    should_quit: bool,
}

impl TuiApp {
    pub fn new(
        catalog: Catalog,
        catalog_source: CatalogSource,
        hw: HardwareProfile,
        cfg: TuiInitialConfig,
    ) -> Self {
        let context_idx = CONTEXT_STEPS
            .iter()
            .position(|&c| c >= cfg.context_length)
            .unwrap_or(1);

        let mut stack_toggles = vec![
            StackToggle {
                role: UseCase::Coding,
                label: "Coding LLM",
                enabled: true,
            },
            StackToggle {
                role: UseCase::General,
                label: "General LLM",
                enabled: false,
            },
            StackToggle {
                role: UseCase::Vision,
                label: "Vision VLM",
                enabled: false,
            },
            StackToggle {
                role: UseCase::Embedding,
                label: "Embedding (RAG)",
                enabled: true,
            },
            StackToggle {
                role: UseCase::Stt,
                label: "Whisper STT",
                enabled: true,
            },
            StackToggle {
                role: UseCase::ImageGen,
                label: "Image Gen (FLUX)",
                enabled: false,
            },
        ];

        let active_tab = if let Some(ref slots) = cfg.initial_stack {
            for t in &mut stack_toggles {
                t.enabled = slots.contains(&t.role);
            }
            ActiveTab::Stack
        } else {
            ActiveTab::Models
        };

        let mut stack_list_state = ListState::default();
        stack_list_state.select(Some(0));

        let mut app = Self {
            catalog,
            catalog_source,
            hw,
            active_tab,
            task_preset: TaskPreset::from_initial(cfg.task, cfg.modality),
            context_idx,
            kv_cache: cfg.kv_cache,
            runtime: cfg.runtime,
            allow_slow: cfg.allow_slow,
            all_quants: cfg.all_quants,
            recommendations: Vec::new(),
            table_state: TableState::default(),
            stack_toggles,
            stack_list_state,
            stack_eval: StackEvaluation {
                verdict: StackVerdict::DoesNotFit,
                total_vram_used_bytes: 0,
                total_ram_used_bytes: 0,
                usable_vram_bytes: 0,
                usable_ram_bytes: 0,
                components: Vec::new(),
                notes: Vec::new(),
            },
            status_message: None,
            exit_print_output: None,
            should_quit: false,
        };
        app.recompute();
        app
    }

    fn current_context(&self) -> u32 {
        CONTEXT_STEPS[self.context_idx]
    }

    fn fit_options(&self) -> FitOptions {
        let (task, modality) = self.task_preset.to_filters();
        FitOptions {
            context_length: self.current_context(),
            task,
            modality,
            kv_cache: self.kv_cache,
            allow_slow: self.allow_slow,
            tensor_parallel: self.runtime == RuntimeFilter::Vllm,
            all_quants: self.all_quants,
        }
    }

    fn recompute(&mut self) {
        let opts = self.fit_options();
        self.recommendations = recommend_models(&self.catalog, &self.hw, &opts);
        if self.recommendations.is_empty() {
            self.table_state.select(None);
        } else {
            let sel = self
                .table_state
                .selected()
                .unwrap_or(0)
                .min(self.recommendations.len() - 1);
            self.table_state.select(Some(sel));
        }

        let active_slots: Vec<UseCase> = self
            .stack_toggles
            .iter()
            .filter(|t| t.enabled)
            .map(|t| t.role)
            .collect();
        self.stack_eval = if active_slots.is_empty() {
            StackEvaluation {
                verdict: StackVerdict::DoesNotFit,
                total_vram_used_bytes: 0,
                total_ram_used_bytes: 0,
                usable_vram_bytes: self.hw.usable_vram_bytes(),
                usable_ram_bytes: self.hw.usable_ram_bytes(),
                components: Vec::new(),
                notes: vec!["Toggle at least one stack role with Space or 1-6.".to_string()],
            }
        } else {
            evaluate_stack(&self.catalog, &self.hw, &active_slots, &opts)
        };
    }

    fn selected_fit(&self) -> Option<&FitAssessment> {
        let idx = self.table_state.selected()?;
        self.recommendations.get(idx)
    }

    fn handle_key(&mut self, code: KeyCode, modifiers: KeyModifiers) {
        if modifiers.contains(KeyModifiers::CONTROL) && code == KeyCode::Char('c') {
            self.should_quit = true;
            return;
        }
        self.status_message = None;

        match code {
            KeyCode::Char('q') | KeyCode::Esc => {
                self.should_quit = true;
            }
            KeyCode::Tab | KeyCode::BackTab => {
                self.active_tab = match self.active_tab {
                    ActiveTab::Models => ActiveTab::Stack,
                    ActiveTab::Stack => ActiveTab::Models,
                };
            }
            KeyCode::Char('[') | KeyCode::Left => {
                if self.context_idx > 0 {
                    self.context_idx -= 1;
                    self.recompute();
                }
            }
            KeyCode::Char(']') | KeyCode::Right => {
                if self.context_idx + 1 < CONTEXT_STEPS.len() {
                    self.context_idx += 1;
                    self.recompute();
                }
            }
            KeyCode::Char('k') if self.active_tab == ActiveTab::Models && modifiers.contains(KeyModifiers::SHIFT) => {
                self.cycle_kv();
            }
            KeyCode::Char('v') => {
                self.cycle_kv();
            }
            KeyCode::Char('r') => {
                self.runtime = match self.runtime {
                    RuntimeFilter::All => RuntimeFilter::LlamaCpp,
                    RuntimeFilter::LlamaCpp => RuntimeFilter::Ollama,
                    RuntimeFilter::Ollama => RuntimeFilter::Vllm,
                    RuntimeFilter::Vllm => RuntimeFilter::All,
                };
                self.recompute();
            }
            KeyCode::Char('t') if self.active_tab == ActiveTab::Models => {
                self.task_preset = self.task_preset.next();
                self.recompute();
            }
            KeyCode::Char('s') => {
                self.allow_slow = !self.allow_slow;
                self.recompute();
            }
            KeyCode::Char('a') => {
                self.all_quants = !self.all_quants;
                self.recompute();
            }
            KeyCode::Char('c') => {
                if let Some(cmd) = self.primary_command_text() {
                    write_osc52_clipboard(&cmd);
                    self.status_message = Some("Copied command to clipboard (OSC 52)!".to_string());
                }
            }
            KeyCode::Enter => {
                self.exit_print_output = self.format_exit_commands();
                self.should_quit = true;
            }
            KeyCode::Down | KeyCode::Char('j') => match self.active_tab {
                ActiveTab::Models => self.move_model_selection(1),
                ActiveTab::Stack => self.move_stack_selection(1),
            },
            KeyCode::Up | KeyCode::Char('k') => match self.active_tab {
                ActiveTab::Models => self.move_model_selection(-1),
                ActiveTab::Stack => self.move_stack_selection(-1),
            },
            KeyCode::Char('g') => {
                if self.active_tab == ActiveTab::Models && !self.recommendations.is_empty() {
                    self.table_state.select(Some(0));
                }
            }
            KeyCode::Char('G') => {
                if self.active_tab == ActiveTab::Models && !self.recommendations.is_empty() {
                    self.table_state.select(Some(self.recommendations.len() - 1));
                }
            }
            KeyCode::Char(' ') if self.active_tab == ActiveTab::Stack => {
                if let Some(idx) = self.stack_list_state.selected() {
                    if let Some(item) = self.stack_toggles.get_mut(idx) {
                        item.enabled = !item.enabled;
                        self.recompute();
                    }
                }
            }
            KeyCode::Char(ch @ '1'..='6') if self.active_tab == ActiveTab::Stack => {
                let idx = (ch as usize) - ('1' as usize);
                if let Some(item) = self.stack_toggles.get_mut(idx) {
                    item.enabled = !item.enabled;
                    self.stack_list_state.select(Some(idx));
                    self.recompute();
                }
            }
            _ => {}
        }
    }

    fn cycle_kv(&mut self) {
        self.kv_cache = match self.kv_cache {
            None => Some(KvCacheType::Fp16),
            Some(KvCacheType::Fp16) => Some(KvCacheType::Q8_0),
            Some(KvCacheType::Q8_0) => Some(KvCacheType::Q4_0),
            Some(KvCacheType::Q4_0) => None,
        };
        self.recompute();
    }

    fn move_model_selection(&mut self, delta: isize) {
        let len = self.recommendations.len();
        if len == 0 {
            return;
        }
        let cur = self.table_state.selected().unwrap_or(0) as isize;
        let next = (cur + delta).clamp(0, (len - 1) as isize) as usize;
        self.table_state.select(Some(next));
    }

    fn move_stack_selection(&mut self, delta: isize) {
        let len = self.stack_toggles.len();
        if len == 0 {
            return;
        }
        let cur = self.stack_list_state.selected().unwrap_or(0) as isize;
        let next = (cur + delta).clamp(0, (len - 1) as isize) as usize;
        self.stack_list_state.select(Some(next));
    }

    fn primary_command_text(&self) -> Option<String> {
        match self.active_tab {
            ActiveTab::Models => {
                let fit = self.selected_fit()?;
                let cmds = generate_commands(fit, &self.hw, self.runtime);
                first_command(&cmds)
            }
            ActiveTab::Stack => {
                let lines: Vec<String> = self
                    .stack_eval
                    .components
                    .iter()
                    .filter_map(|c| c.assessment.as_ref())
                    .filter_map(|f| first_command(&generate_commands(f, &self.hw, self.runtime)))
                    .collect();
                if lines.is_empty() {
                    None
                } else {
                    Some(lines.join("\n"))
                }
            }
        }
    }

    fn format_exit_commands(&self) -> Option<String> {
        match self.active_tab {
            ActiveTab::Models => {
                let fit = self.selected_fit()?;
                let cmds = generate_commands(fit, &self.hw, self.runtime);
                let mut out = format!(
                    "Selected: {} [{}] — {} ({}, total {})\n",
                    fit.model_name,
                    fit.quant_name,
                    fit.tier,
                    fit.performance_label,
                    format_gib(fit.total_bytes)
                );
                if let Some(c) = cmds.llama_server {
                    out.push_str(&format!("  llama.cpp : {c}\n"));
                }
                if let Some(c) = cmds.ollama {
                    out.push_str(&format!("  ollama    : {c}\n"));
                }
                if let Some(c) = cmds.vllm {
                    out.push_str(&format!("  vllm      : {c}\n"));
                }
                if let Some(c) = cmds.specialized {
                    out.push_str(&format!("  runtime   : {c}\n"));
                }
                Some(out)
            }
            ActiveTab::Stack => {
                let mut out = format!("Stack Verdict: {}\n", self.stack_eval.verdict);
                for comp in &self.stack_eval.components {
                    if let Some(fit) = &comp.assessment {
                        out.push_str(&format!(
                            "\n[{}] {} ({})\n",
                            comp.role, fit.model_name, fit.quant_name
                        ));
                        let cmds = generate_commands(fit, &self.hw, self.runtime);
                        if let Some(c) = cmds.llama_server {
                            out.push_str(&format!("  llama.cpp : {c}\n"));
                        }
                        if let Some(c) = cmds.ollama {
                            out.push_str(&format!("  ollama    : {c}\n"));
                        }
                        if let Some(c) = cmds.vllm {
                            out.push_str(&format!("  vllm      : {c}\n"));
                        }
                        if let Some(c) = cmds.specialized {
                            out.push_str(&format!("  runtime   : {c}\n"));
                        }
                    }
                }
                Some(out)
            }
        }
    }

    pub fn draw(&mut self, frame: &mut Frame) {
        let root = Layout::default()
            .direction(Direction::Vertical)
            .constraints([
                Constraint::Length(3), // Header & tabs
                Constraint::Length(3), // Controls bar
                Constraint::Min(10),   // Main content
                Constraint::Length(2), // Footer keybinds
            ])
            .split(frame.area());

        self.draw_header(frame, root[0]);
        self.draw_controls(frame, root[1]);
        match self.active_tab {
            ActiveTab::Models => self.draw_models_tab(frame, root[2]),
            ActiveTab::Stack => self.draw_stack_tab(frame, root[2]),
        }
        self.draw_footer(frame, root[3]);
    }

    fn draw_header(&self, frame: &mut Frame, area: Rect) {
        let chunks = Layout::default()
            .direction(Direction::Horizontal)
            .constraints([Constraint::Length(32), Constraint::Min(30)])
            .split(area);

        let selected_tab = match self.active_tab {
            ActiveTab::Models => 0,
            ActiveTab::Stack => 1,
        };
        let tabs = Tabs::new(vec![" Models ", " Stack Builder "])
            .block(
                Block::default()
                    .borders(Borders::ALL)
                    .title(" what-llm ")
                    .title_style(Style::default().fg(Color::Cyan).add_modifier(Modifier::BOLD)),
            )
            .select(selected_tab)
            .highlight_style(
                Style::default()
                    .fg(Color::Black)
                    .bg(Color::Cyan)
                    .add_modifier(Modifier::BOLD),
            );
        frame.render_widget(tabs, chunks[0]);

        let gpu_text = if self.hw.gpus.is_empty() {
            "CPU Only".to_string()
        } else if self.hw.gpu_count() > 1 {
            format!(
                "{}x {} ({} usable)",
                self.hw.gpu_count(),
                self.hw.gpus[0].name,
                format_gib(self.hw.usable_vram_bytes())
            )
        } else {
            format!(
                "{} ({} usable)",
                self.hw.gpus[0].name,
                format_gib(self.hw.usable_vram_bytes())
            )
        };

        let bw_tag = if self.hw.ram_bandwidth_measured {
            "measured"
        } else {
            "est"
        };
        let hw_line = Line::from(vec![
            Span::styled("GPU: ", Style::default().fg(Color::DarkGray)),
            Span::styled(gpu_text, Style::default().fg(Color::Green)),
            Span::raw("  |  "),
            Span::styled("RAM: ", Style::default().fg(Color::DarkGray)),
            Span::styled(
                format!(
                    "{} ({:.1} GB/s {})",
                    format_gib(self.hw.ram_total_bytes),
                    self.hw.ram_bandwidth_gb_s,
                    bw_tag
                ),
                Style::default().fg(Color::Yellow),
            ),
            Span::raw("  |  "),
            Span::styled(
                format!(
                    "{:?} {}",
                    self.catalog_source,
                    self.catalog
                        .generated_at
                        .get(0..10)
                        .unwrap_or(&self.catalog.generated_at)
                ),
                Style::default().fg(Color::DarkGray),
            ),
        ]);

        let hw_widget = Paragraph::new(hw_line).block(
            Block::default()
                .borders(Borders::ALL)
                .title(" Hardware Profile "),
        );
        frame.render_widget(hw_widget, chunks[1]);
    }

    fn draw_controls(&self, frame: &mut Frame, area: Rect) {
        let kv_label = self
            .kv_cache
            .map(|k| k.to_string())
            .unwrap_or_else(|| "auto".to_string());

        let mut spans = vec![
            Span::styled(" [t] Task: ", Style::default().fg(Color::DarkGray)),
            Span::styled(
                self.task_preset.label(),
                Style::default()
                    .fg(Color::Cyan)
                    .add_modifier(Modifier::BOLD),
            ),
            Span::raw("   "),
            Span::styled("[[/]] Context: ", Style::default().fg(Color::DarkGray)),
            Span::styled(
                format!("{}", self.current_context()),
                Style::default()
                    .fg(Color::Yellow)
                    .add_modifier(Modifier::BOLD),
            ),
            Span::raw("   "),
            Span::styled("[v] KV Cache: ", Style::default().fg(Color::DarkGray)),
            Span::styled(
                kv_label,
                Style::default()
                    .fg(Color::Magenta)
                    .add_modifier(Modifier::BOLD),
            ),
            Span::raw("   "),
            Span::styled("[r] Runtime: ", Style::default().fg(Color::DarkGray)),
            Span::styled(
                self.runtime.to_string(),
                Style::default()
                    .fg(Color::Green)
                    .add_modifier(Modifier::BOLD),
            ),
            Span::raw("   "),
            Span::styled("[s] Slow: ", Style::default().fg(Color::DarkGray)),
            Span::raw(if self.allow_slow { "on" } else { "penalized" }),
            Span::raw("   "),
            Span::styled("[a] Quants: ", Style::default().fg(Color::DarkGray)),
            Span::raw(if self.all_quants { "all" } else { "best" }),
        ];

        if let Some(msg) = &self.status_message {
            spans.push(Span::raw("   "));
            spans.push(Span::styled(
                msg.as_str(),
                Style::default()
                    .fg(Color::LightGreen)
                    .add_modifier(Modifier::BOLD),
            ));
        }

        let bar = Paragraph::new(Line::from(spans)).block(
            Block::default()
                .borders(Borders::ALL)
                .title(" Live Tuning Controls "),
        );
        frame.render_widget(bar, area);
    }

    fn draw_models_tab(&mut self, frame: &mut Frame, area: Rect) {
        let chunks = Layout::default()
            .direction(Direction::Vertical)
            .constraints([Constraint::Percentage(56), Constraint::Percentage(44)])
            .split(area);

        // Top: Recommendations table
        let header = Row::new(vec![
            "#",
            "Model",
            "Type",
            "Quant",
            "Fit",
            "VRAM / RAM",
            "KV Cache",
            "Est. Speed",
            "Score",
        ])
        .style(
            Style::default()
                .fg(Color::Cyan)
                .add_modifier(Modifier::BOLD),
        )
        .bottom_margin(1);

        let rows: Vec<Row> = self
            .recommendations
            .iter()
            .enumerate()
            .map(|(idx, fit)| {
                let tier_style = match fit.tier {
                    FitTier::FullGpu => Style::default().fg(Color::Green),
                    FitTier::MoeOffload => Style::default().fg(Color::Cyan),
                    FitTier::PartialOffload => Style::default().fg(Color::Yellow),
                    FitTier::CpuOnly => Style::default().fg(Color::LightRed),
                    FitTier::DoesNotFit => Style::default().fg(Color::Red),
                };
                let tier_text = match fit.tier {
                    FitTier::PartialOffload => {
                        format!("Partial ({}/{})", fit.gpu_layers, fit.total_layers)
                    }
                    other => other.to_string(),
                };
                let mem = if fit.ram_used_bytes == 0 {
                    format_gib(fit.vram_used_bytes)
                } else if fit.vram_used_bytes == 0 {
                    format!("0 / {}", format_gib(fit.ram_used_bytes))
                } else {
                    format!(
                        "{} / {}",
                        format_gib(fit.vram_used_bytes),
                        format_gib(fit.ram_used_bytes)
                    )
                };
                let kv = if matches!(fit.modality, Modality::Text | Modality::Vision) {
                    format!("{} ({})", fit.kv_cache_type, format_gib(fit.kv_cache_bytes))
                } else {
                    "-".to_string()
                };

                Row::new(vec![
                    Cell::from(format!("{}", idx + 1)),
                    Cell::from(fit.model_name.clone())
                        .style(Style::default().add_modifier(Modifier::BOLD)),
                    Cell::from(fit.modality.to_string()),
                    Cell::from(fit.quant_name.clone()),
                    Cell::from(tier_text).style(tier_style),
                    Cell::from(mem),
                    Cell::from(kv),
                    Cell::from(fit.performance_label.clone()),
                    Cell::from(format!("{:.1}", fit.score)),
                ])
            })
            .collect();

        let widths = [
            Constraint::Length(3),
            Constraint::Min(22),
            Constraint::Length(9),
            Constraint::Length(8),
            Constraint::Length(16),
            Constraint::Length(18),
            Constraint::Length(15),
            Constraint::Length(14),
            Constraint::Length(6),
        ];

        let table = Table::new(rows, widths)
            .header(header)
            .block(
                Block::default()
                    .borders(Borders::ALL)
                    .title(format!(
                        " Matching Models ({}) ",
                        self.recommendations.len()
                    )),
            )
            .row_highlight_style(
                Style::default()
                    .bg(Color::Rgb(41, 46, 66))
                    .add_modifier(Modifier::BOLD),
            )
            .highlight_symbol("▶ ");

        frame.render_stateful_widget(table, chunks[0], &mut self.table_state);

        // Bottom: Inspector (Left: Memory + Notes, Right: Ready-to-Run Commands)
        let detail = Layout::default()
            .direction(Direction::Horizontal)
            .constraints([Constraint::Percentage(42), Constraint::Percentage(58)])
            .split(chunks[1]);

        if let Some(fit) = self.selected_fit() {
            self.draw_model_inspector(frame, detail[0], fit);
            self.draw_model_commands(frame, detail[1], fit);
        } else {
            let empty = Paragraph::new(
                "No models fit the current hardware & filter constraints.\nTry lowering context ([), switching KV cache to q8_0/q4_0 (v), or toggling slow models (s).",
            )
            .block(Block::default().borders(Borders::ALL).title(" Details "))
            .wrap(Wrap { trim: true });
            frame.render_widget(empty, chunks[1]);
        }
    }

    fn draw_model_inspector(&self, frame: &mut Frame, area: Rect, fit: &FitAssessment) {
        let block = Block::default()
            .borders(Borders::ALL)
            .title(format!(" {} [{}] ", fit.model_name, fit.quant_name));
        let inner = block.inner(area);
        frame.render_widget(block, area);

        let parts = Layout::default()
            .direction(Direction::Vertical)
            .constraints([Constraint::Length(2), Constraint::Min(4)])
            .split(inner);

        let usable_vram = self.hw.usable_vram_bytes();
        let vram_ratio = if usable_vram > 0 {
            (fit.vram_used_bytes as f64 / usable_vram as f64).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let gauge_color = if vram_ratio > 0.95 {
            Color::Yellow
        } else {
            Color::Green
        };
        let gauge = Gauge::default()
            .gauge_style(Style::default().fg(gauge_color).bg(Color::Rgb(30, 34, 48)))
            .ratio(vram_ratio)
            .label(format!(
                "VRAM: {} / {} ({:.0}%)",
                format_gib(fit.vram_used_bytes),
                format_gib(usable_vram),
                vram_ratio * 100.0
            ));
        frame.render_widget(gauge, parts[0]);

        let mut lines = vec![
            Line::from(vec![
                Span::styled("Breakdown: ", Style::default().fg(Color::DarkGray)),
                Span::raw(format!(
                    "Weights {} + KV {} + Overhead {} = {}",
                    format_gib(fit.weights_bytes),
                    format_gib(fit.kv_cache_bytes),
                    format_gib(fit.overhead_bytes),
                    format_gib(fit.total_bytes),
                )),
            ]),
            Line::from(vec![
                Span::styled("Fit / Perf: ", Style::default().fg(Color::DarkGray)),
                Span::styled(
                    format!("{}  •  {}", fit.tier, fit.performance_label),
                    Style::default().fg(Color::Cyan),
                ),
            ]),
            Line::from(vec![
                Span::styled("HF Repo: ", Style::default().fg(Color::DarkGray)),
                Span::raw(format!("{}/{}", fit.hf_repo, fit.filename)),
            ]),
        ];

        if let Some(note) = &fit.optimization_note {
            lines.push(Line::from(vec![
                Span::styled(
                    "[auto-tuned] ",
                    Style::default()
                        .fg(Color::Green)
                        .add_modifier(Modifier::BOLD),
                ),
                Span::raw(note.as_str()),
            ]));
        }
        for w in &fit.warnings {
            lines.push(Line::from(vec![
                Span::styled(
                    "[warn] ",
                    Style::default()
                        .fg(Color::Yellow)
                        .add_modifier(Modifier::BOLD),
                ),
                Span::raw(w.as_str()),
            ]));
        }

        let info = Paragraph::new(lines).wrap(Wrap { trim: true });
        frame.render_widget(info, parts[1]);
    }

    fn draw_model_commands(&self, frame: &mut Frame, area: Rect, fit: &FitAssessment) {
        let cmds = generate_commands(fit, &self.hw, self.runtime);
        let mut lines = Vec::new();

        if let Some(c) = cmds.llama_server {
            lines.push(Line::from(Span::styled(
                "llama.cpp:",
                Style::default()
                    .fg(Color::Cyan)
                    .add_modifier(Modifier::BOLD),
            )));
            lines.push(Line::from(format!("  {c}")));
            lines.push(Line::from(""));
        }
        if let Some(c) = cmds.ollama {
            lines.push(Line::from(Span::styled(
                "ollama:",
                Style::default()
                    .fg(Color::Green)
                    .add_modifier(Modifier::BOLD),
            )));
            lines.push(Line::from(format!("  {c}")));
            lines.push(Line::from(""));
        }
        if let Some(c) = cmds.vllm {
            lines.push(Line::from(Span::styled(
                "vllm:",
                Style::default()
                    .fg(Color::Magenta)
                    .add_modifier(Modifier::BOLD),
            )));
            lines.push(Line::from(format!("  {c}")));
            lines.push(Line::from(""));
        }
        if let Some(c) = cmds.specialized {
            lines.push(Line::from(Span::styled(
                "runtime:",
                Style::default()
                    .fg(Color::Yellow)
                    .add_modifier(Modifier::BOLD),
            )));
            lines.push(Line::from(format!("  {c}")));
        }

        let widget = Paragraph::new(lines)
            .block(
                Block::default()
                    .borders(Borders::ALL)
                    .title(" Ready-to-Run Commands (c: copy, Enter: print & exit) "),
            )
            .wrap(Wrap { trim: false });
        frame.render_widget(widget, area);
    }

    fn draw_stack_tab(&mut self, frame: &mut Frame, area: Rect) {
        let top_bottom = Layout::default()
            .direction(Direction::Vertical)
            .constraints([Constraint::Length(10), Constraint::Min(10)])
            .split(area);

        // Top row: Left = Role toggles, Right = Combined VRAM/RAM budget gauges & verdict
        let top = Layout::default()
            .direction(Direction::Horizontal)
            .constraints([Constraint::Length(32), Constraint::Min(40)])
            .split(top_bottom[0]);

        let items: Vec<ListItem> = self
            .stack_toggles
            .iter()
            .enumerate()
            .map(|(i, t)| {
                let mark = if t.enabled { "[x]" } else { "[ ]" };
                let style = if t.enabled {
                    Style::default()
                        .fg(Color::Green)
                        .add_modifier(Modifier::BOLD)
                } else {
                    Style::default().fg(Color::DarkGray)
                };
                ListItem::new(format!("{} {}. {}", mark, i + 1, t.label)).style(style)
            })
            .collect();

        let list = List::new(items)
            .block(
                Block::default()
                    .borders(Borders::ALL)
                    .title(" Stack Roles (Space / 1-6) "),
            )
            .highlight_style(Style::default().bg(Color::Rgb(41, 46, 66)))
            .highlight_symbol("▶ ");
        frame.render_stateful_widget(list, top[0], &mut self.stack_list_state);

        // Right top: Verdict + Gauges
        let budget_block = Block::default()
            .borders(Borders::ALL)
            .title(" Simultaneous Stack Budget ");
        let budget_inner = budget_block.inner(top[1]);
        frame.render_widget(budget_block, top[1]);

        let b_rows = Layout::default()
            .direction(Direction::Vertical)
            .constraints([
                Constraint::Length(2),
                Constraint::Length(2),
                Constraint::Length(2),
                Constraint::Min(1),
            ])
            .split(budget_inner);

        let verdict_color = match self.stack_eval.verdict {
            StackVerdict::FitsAllInVram => Color::Green,
            StackVerdict::FitsWithOffload => Color::Cyan,
            StackVerdict::FitsWithSwapping => Color::Yellow,
            StackVerdict::DoesNotFit => Color::Red,
        };
        let verdict = Paragraph::new(Line::from(vec![
            Span::styled("Verdict: ", Style::default().fg(Color::DarkGray)),
            Span::styled(
                self.stack_eval.verdict.to_string(),
                Style::default()
                    .fg(verdict_color)
                    .add_modifier(Modifier::BOLD),
            ),
        ]));
        frame.render_widget(verdict, b_rows[0]);

        let vram_ratio = if self.stack_eval.usable_vram_bytes > 0 {
            (self.stack_eval.total_vram_used_bytes as f64
                / self.stack_eval.usable_vram_bytes as f64)
                .clamp(0.0, 1.0)
        } else {
            0.0
        };
        let vram_gauge = Gauge::default()
            .gauge_style(Style::default().fg(verdict_color).bg(Color::Rgb(30, 34, 48)))
            .ratio(vram_ratio)
            .label(format!(
                "VRAM: {} / {} usable ({} free)",
                format_gib(self.stack_eval.total_vram_used_bytes),
                format_gib(self.stack_eval.usable_vram_bytes),
                format_gib(
                    self.stack_eval
                        .usable_vram_bytes
                        .saturating_sub(self.stack_eval.total_vram_used_bytes)
                )
            ));
        frame.render_widget(vram_gauge, b_rows[1]);

        let ram_ratio = if self.stack_eval.usable_ram_bytes > 0 {
            (self.stack_eval.total_ram_used_bytes as f64 / self.stack_eval.usable_ram_bytes as f64)
                .clamp(0.0, 1.0)
        } else {
            0.0
        };
        let ram_gauge = Gauge::default()
            .gauge_style(Style::default().fg(Color::Blue).bg(Color::Rgb(30, 34, 48)))
            .ratio(ram_ratio)
            .label(if self.hw.is_unified_memory {
                "RAM: Unified memory (included in VRAM budget)".to_string()
            } else {
                format!(
                    "RAM Offload: {} / {} usable",
                    format_gib(self.stack_eval.total_ram_used_bytes),
                    format_gib(self.stack_eval.usable_ram_bytes)
                )
            });
        frame.render_widget(ram_gauge, b_rows[2]);

        if let Some(note) = self.stack_eval.notes.first() {
            let note_p = Paragraph::new(Span::styled(
                note.as_str(),
                Style::default().fg(Color::Yellow),
            ))
            .wrap(Wrap { trim: true });
            frame.render_widget(note_p, b_rows[3]);
        }

        // Bottom row: Left = Component table, Right = Stack commands
        let bottom = Layout::default()
            .direction(Direction::Horizontal)
            .constraints([Constraint::Percentage(54), Constraint::Percentage(46)])
            .split(top_bottom[1]);

        let comp_rows: Vec<Row> = self
            .stack_eval
            .components
            .iter()
            .map(|c| {
                if let Some(f) = &c.assessment {
                    let short_fit = match f.tier {
                        FitTier::FullGpu => "Full GPU",
                        FitTier::MoeOffload => "MoE CPU",
                        FitTier::PartialOffload => "Partial",
                        FitTier::CpuOnly => "CPU",
                        FitTier::DoesNotFit => "No Fit",
                    };
                    Row::new(vec![
                        Cell::from(c.role.to_string())
                            .style(Style::default().add_modifier(Modifier::BOLD)),
                        Cell::from(f.model_name.clone()),
                        Cell::from(f.quant_name.clone()),
                        Cell::from(short_fit),
                        Cell::from(format_gib(f.vram_used_bytes)),
                        Cell::from(f.performance_label.clone()),
                    ])
                } else {
                    Row::new(vec![
                        Cell::from(c.role.to_string()),
                        Cell::from("—"),
                        Cell::from("—"),
                        Cell::from("No Fit").style(Style::default().fg(Color::Red)),
                        Cell::from("-"),
                        Cell::from("-"),
                    ])
                }
            })
            .collect();

        let comp_table = Table::new(
            comp_rows,
            [
                Constraint::Length(9),
                Constraint::Min(18),
                Constraint::Length(6),
                Constraint::Length(8),
                Constraint::Length(8),
                Constraint::Length(14),
            ],
        )
        .header(
            Row::new(vec!["Role", "Model", "Quant", "Fit", "VRAM", "Perf"]).style(
                Style::default()
                    .fg(Color::Cyan)
                    .add_modifier(Modifier::BOLD),
            ),
        )
        .block(
            Block::default()
                .borders(Borders::ALL)
                .title(" Allocated Components "),
        );
        frame.render_widget(comp_table, bottom[0]);

        let mut cmd_lines = Vec::new();
        for comp in &self.stack_eval.components {
            if let Some(fit) = &comp.assessment {
                cmd_lines.push(Line::from(Span::styled(
                    format!("[{}] {} ({})", comp.role, fit.model_name, fit.quant_name),
                    Style::default()
                        .fg(Color::Cyan)
                        .add_modifier(Modifier::BOLD),
                )));
                let cmds = generate_commands(fit, &self.hw, self.runtime);
                if let Some(c) = first_command(&cmds) {
                    cmd_lines.push(Line::from(format!("  {c}")));
                }
                cmd_lines.push(Line::from(""));
            }
        }
        let cmd_widget = Paragraph::new(cmd_lines)
            .block(
                Block::default()
                    .borders(Borders::ALL)
                    .title(" Stack Launch Commands (Enter: print all) "),
            )
            .wrap(Wrap { trim: false });
        frame.render_widget(cmd_widget, bottom[1]);
    }

    fn draw_footer(&self, frame: &mut Frame, area: Rect) {
        let help = match self.active_tab {
            ActiveTab::Models => {
                " Tab: Stack │ ↑/↓: Nav │ t: Task │ [/]: Ctx │ v: KV │ r: Runtime │ s: Slow │ a: Quants │ c: Copy │ Enter: Print │ q: Quit "
            }
            ActiveTab::Stack => {
                " Tab: Models │ ↑/↓: Move │ Space/1-6: Toggle │ [/]: Ctx │ v: KV │ r: Runtime │ c: Copy │ Enter: Print │ q: Quit "
            }
        };
        let footer = Paragraph::new(Line::from(Span::styled(
            help,
            Style::default().fg(Color::DarkGray),
        )));
        frame.render_widget(footer, area);
    }
}

fn first_command(cmds: &GeneratedCommands) -> Option<String> {
    cmds.llama_server
        .clone()
        .or_else(|| cmds.vllm.clone())
        .or_else(|| cmds.ollama.clone())
        .or_else(|| cmds.specialized.clone())
}

/// Sends an OSC 52 clipboard sequence (works locally and over SSH without C clipboard deps).
fn write_osc52_clipboard(text: &str) {
    let encoded = base64_encode(text.as_bytes());
    let mut stdout = io::stdout();
    let _ = write!(stdout, "\x1b]52;c;{encoded}\x07");
    let _ = stdout.flush();
}

fn base64_encode(input: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(input.len().div_ceil(3) * 4);
    for chunk in input.chunks(3) {
        let b0 = chunk[0] as u32;
        let b1 = *chunk.get(1).unwrap_or(&0) as u32;
        let b2 = *chunk.get(2).unwrap_or(&0) as u32;
        let triple = (b0 << 16) | (b1 << 8) | b2;
        out.push(TABLE[((triple >> 18) & 0x3F) as usize] as char);
        out.push(TABLE[((triple >> 12) & 0x3F) as usize] as char);
        if chunk.len() > 1 {
            out.push(TABLE[((triple >> 6) & 0x3F) as usize] as char);
        } else {
            out.push('=');
        }
        if chunk.len() > 2 {
            out.push(TABLE[(triple & 0x3F) as usize] as char);
        } else {
            out.push('=');
        }
    }
    out
}

struct TerminalGuard;

impl Drop for TerminalGuard {
    fn drop(&mut self) {
        let _ = disable_raw_mode();
        let _ = execute!(io::stdout(), LeaveAlternateScreen);
    }
}

/// Runs the interactive ratatui TUI and optionally returns formatted commands to print after exit.
pub fn run_tui(
    catalog: Catalog,
    catalog_source: CatalogSource,
    hw: HardwareProfile,
    cfg: TuiInitialConfig,
) -> Result<Option<String>> {
    enable_raw_mode()?;
    let mut stdout = io::stdout();
    execute!(stdout, EnterAlternateScreen)?;
    let _guard = TerminalGuard;

    let backend = CrosstermBackend::new(stdout);
    let mut terminal = Terminal::new(backend)?;
    terminal.clear()?;

    let mut app = TuiApp::new(catalog, catalog_source, hw, cfg);
    run_event_loop(&mut terminal, &mut app)?;

    drop(terminal);
    drop(_guard);

    Ok(app.exit_print_output)
}

fn run_event_loop<B>(terminal: &mut Terminal<B>, app: &mut TuiApp) -> Result<()>
where
    B: Backend,
    B::Error: Send + Sync + 'static,
{
    while !app.should_quit {
        terminal.draw(|f| app.draw(f))?;
        if event::poll(Duration::from_millis(120))? {
            if let Event::Key(key) = event::read()? {
                if key.kind == KeyEventKind::Press {
                    app.handle_key(key.code, key.modifiers);
                }
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use ratatui::backend::TestBackend;
    use what_llm_core::catalog::load_best_catalog;
    use what_llm_core::hardware::{detect_hardware, HardwareOverrides};

    const EMBEDDED: &[u8] = include_bytes!("../../../data/models.json.zst");

    #[test]
    fn tui_renders_both_models_and_stack_tabs_cleanly() {
        let (catalog, source) = load_best_catalog(EMBEDDED).expect("load embedded");
        let hw = detect_hardware(&HardwareOverrides {
            gpu_name: Some("RTX 4090".to_string()),
            vram_gb: Some(24.0),
            ram_gb: Some(64.0),
            run_benchmark: false,
            ..Default::default()
        });
        let cfg = TuiInitialConfig {
            context_length: 16384,
            task: None,
            modality: None,
            kv_cache: None,
            runtime: RuntimeFilter::All,
            allow_slow: false,
            all_quants: false,
            initial_stack: None,
        };
        let mut app = TuiApp::new(catalog, source, hw, cfg);
        let backend = TestBackend::new(120, 36);
        let mut terminal = Terminal::new(backend).expect("test terminal");

        // Render Models tab
        terminal.draw(|f| app.draw(f)).expect("draw models tab");
        // Switch to Stack Builder tab and toggle FLUX on
        app.handle_key(KeyCode::Tab, KeyModifiers::NONE);
        assert_eq!(app.active_tab, ActiveTab::Stack);
        app.handle_key(KeyCode::Char('6'), KeyModifiers::NONE);
        terminal.draw(|f| app.draw(f)).expect("draw stack tab");
    }

    #[test]
    fn base64_encodes_rfc4648_vectors() {
        assert_eq!(base64_encode(b""), "");
        assert_eq!(base64_encode(b"f"), "Zg==");
        assert_eq!(base64_encode(b"fo"), "Zm8=");
        assert_eq!(base64_encode(b"foo"), "Zm9v");
        assert_eq!(base64_encode(b"foobar"), "Zm9vYmFy");
    }
}
