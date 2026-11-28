//! Shows and hides the floating pill.
//!
//! With auto-hide on (Settings → Appearance), the pill tucks itself away after
//! `pill_hide_after_secs` with no dictation and comes back the moment the next
//! dictation starts. It never hides mid-recording, mid-transcription or while a
//! model is loading.
//!
//! Hiding from the tray ("Show / Hide Pill") is a stronger, user-chosen hide:
//! dictation won't bring the pill back until it's shown from the tray again.
//!
//! On Windows the pill is shown with `SW_SHOWNOACTIVATE`. Tauri's `show()`
//! activates the window, and stealing focus as a dictation starts would send the
//! paste to the pill instead of the field the user is typing in. Hiding goes
//! through the same raw call so tao's cached visibility flag never goes stale
//! (tao skips the `ShowWindow` call when it thinks the flag hasn't changed).

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use tauri::{AppHandle, Listener, Manager};

use crate::settings::SettingsState;

const PILL: &str = "pill";

pub struct PillVisibility {
    /// Hidden from the tray; dictation must not bring the pill back.
    user_hidden: AtomicBool,
    /// Hidden by us for inactivity; the next dictation shows it again.
    auto_hidden: AtomicBool,
    /// Recording or transcribing (last `pill:state` was listening/busy).
    dictating: AtomicBool,
    /// A model is loading into VRAM ("Loading model…" on the pill).
    loading: AtomicBool,
    last_activity: Mutex<Instant>,
}

impl PillVisibility {
    fn new() -> Arc<Self> {
        Arc::new(Self {
            user_hidden: AtomicBool::new(false),
            auto_hidden: AtomicBool::new(false),
            dictating: AtomicBool::new(false),
            loading: AtomicBool::new(false),
            last_activity: Mutex::new(Instant::now()),
        })
    }

    fn bump(&self) {
        *self.last_activity.lock().unwrap() = Instant::now();
    }

    /// Bring the pill back if (and only if) we were the ones who hid it.
    fn reveal(&self, app: &AppHandle) {
        if self.auto_hidden.swap(false, Ordering::SeqCst)
            && !self.user_hidden.load(Ordering::SeqCst)
        {
            crate::vlog!("[pill] activity: showing pill");
            set_shown(app, true);
        }
    }
}

/// Show/hide the pill without ever giving it focus.
fn set_shown(app: &AppHandle, shown: bool) {
    let handle = app.clone();
    // Window calls belong on the UI thread; the callers here are the tick
    // thread, event listeners and the tray handler.
    let _ = app.run_on_main_thread(move || {
        let Some(w) = handle.get_webview_window(PILL) else {
            return;
        };
        #[cfg(windows)]
        if let Ok(hwnd) = w.hwnd() {
            use windows::Win32::UI::WindowsAndMessaging::{
                ShowWindow, SW_HIDE, SW_SHOWNOACTIVATE,
            };
            unsafe {
                let _ = ShowWindow(hwnd, if shown { SW_SHOWNOACTIVATE } else { SW_HIDE });
            }
            if shown {
                // Re-insert at the top of the topmost band (SWP_NOACTIVATE).
                let _ = w.set_always_on_top(false);
                let _ = w.set_always_on_top(true);
            }
            return;
        }
        let _ = if shown { w.show() } else { w.hide() };
    });
}

fn is_shown(app: &AppHandle) -> bool {
    app.get_webview_window(PILL)
        .and_then(|w| w.is_visible().ok())
        .unwrap_or(false)
}

/// Tray "Show / Hide Pill".
pub fn toggle_from_tray(app: &AppHandle) {
    let vis = app.state::<Arc<PillVisibility>>();
    vis.auto_hidden.store(false, Ordering::SeqCst);
    if is_shown(app) {
        vis.user_hidden.store(true, Ordering::SeqCst);
        set_shown(app, false);
    } else {
        vis.user_hidden.store(false, Ordering::SeqCst);
        // Fresh countdown, so it doesn't vanish right after being shown.
        vis.bump();
        set_shown(app, true);
    }
}

/// Register the state, the activity listeners and the idle-check thread.
pub fn init(app: &AppHandle) {
    let vis = PillVisibility::new();
    app.manage(vis.clone());

    {
        let (vis, app2) = (vis.clone(), app.clone());
        app.listen_any("pill:state", move |event| {
            let state: String = serde_json::from_str(event.payload()).unwrap_or_default();
            let dictating = matches!(state.as_str(), "listening" | "busy");
            vis.dictating.store(dictating, Ordering::SeqCst);
            vis.bump();
            if dictating {
                vis.reveal(&app2);
            }
        });
    }
    {
        let (vis, app2) = (vis.clone(), app.clone());
        app.listen_any("model:loading", move |_| {
            vis.loading.store(true, Ordering::SeqCst);
            vis.bump();
            vis.reveal(&app2);
        });
    }
    for done in ["model:loaded", "model:load-error"] {
        let vis = vis.clone();
        app.listen_any(done, move |_| {
            vis.loading.store(false, Ordering::SeqCst);
            vis.bump();
        });
    }

    let app = app.clone();
    std::thread::spawn(move || loop {
        std::thread::sleep(Duration::from_secs(1));
        let (enabled, after) = {
            let s = app.state::<SettingsState>();
            let g = s.0.lock().unwrap();
            (g.pill_auto_hide, g.pill_hide_after_secs.max(10))
        };

        if !enabled {
            // Auto-hide was just switched off while the pill was tucked away.
            if vis.auto_hidden.swap(false, Ordering::SeqCst)
                && !vis.user_hidden.load(Ordering::SeqCst)
            {
                set_shown(&app, true);
            }
            continue;
        }
        if vis.auto_hidden.load(Ordering::SeqCst)
            || vis.user_hidden.load(Ordering::SeqCst)
            || vis.dictating.load(Ordering::SeqCst)
            || vis.loading.load(Ordering::SeqCst)
        {
            continue;
        }
        let idle = vis.last_activity.lock().unwrap().elapsed();
        if idle >= Duration::from_secs(after as u64) && is_shown(&app) {
            crate::vlog!("[pill] idle {}s: hiding pill", idle.as_secs());
            vis.auto_hidden.store(true, Ordering::SeqCst);
            set_shown(&app, false);
            // A dictation that started between the checks above and the hide
            // saw `auto_hidden == false` and didn't reveal; undo the hide.
            if vis.dictating.load(Ordering::SeqCst) || vis.loading.load(Ordering::SeqCst) {
                vis.reveal(&app);
            }
        }
    });
}
