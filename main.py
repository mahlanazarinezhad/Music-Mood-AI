import threading
import time
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox

import customtkinter as ctk
import joblib
import numpy as np
import opensmile
import pandas as pd

try:
    import pygame
except ImportError:
    pygame = None

try:
    from mutagen import File as MutagenFile
except ImportError:
    MutagenFile = None


# ---------------- CONFIG ----------------
ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("blue")

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "music_mood_model.joblib"
SUPPORTED_EXTENSIONS = {".wav", ".mp3", ".flac", ".ogg", ".m4a"}

COLORS = {
    "bg": "#0B1020",
    "card": "#151F35",
    "card_alt": "#1B2943",
    "accent": "#9B8CFF",
    "accent2": "#42D6C5",
    "text": "#F7F7FF",
    "muted": "#AAB5CC",
    "success": "#5DDBB0",
    "warning": "#F6C76B",
}


class MusicMoodApp(ctk.CTk):
    def __init__(self):
        super().__init__()

        self.title("Music Mood AI | Emotion Analysis")
        self.geometry("1040x900")
        self.minsize(860, 800)
        self.configure(fg_color=COLORS["bg"])
        self.protocol("WM_DELETE_WINDOW", self.on_close)

        self.audio_path = None
        self.model_data = None
        self.analysis_running = False
        self.closing = False
        self.playback_available = pygame is not None
        self.playback_duration = 0.0
        self.playback_started_at = 0.0
        self.playback_elapsed_before_pause = 0.0
        self.playback_paused = False
        self.playback_active = False
        if self.playback_available:
            try:
                pygame.mixer.init()
            except Exception:
                self.playback_available = False

        # Keep the feature extractors identical to the model's expected
        # OpenSMILE ComParE_2016 LLD + LLD_Deltas representation.
        self.smile_base = opensmile.Smile(
            feature_set=opensmile.FeatureSet.ComParE_2016,
            feature_level=opensmile.FeatureLevel.LowLevelDescriptors,
        )
        self.smile_delta = opensmile.Smile(
            feature_set=opensmile.FeatureSet.ComParE_2016,
            feature_level=opensmile.FeatureLevel.LowLevelDescriptors_Deltas,
        )

        self.build_ui()
        self.load_model()

    def build_ui(self):
        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(6, weight=1)

        header = ctk.CTkFrame(self, fg_color="transparent")
        header.grid(row=0, column=0, padx=34, pady=(24, 10), sticky="ew")
        header.grid_columnconfigure(0, weight=1)
        ctk.CTkLabel(header, text="♫  MUSIC MOOD AI", font=("Arial", 30, "bold"),
                     text_color=COLORS["text"]).grid(row=0, column=0, sticky="w")
        ctk.CTkLabel(header, text="Understand the feeling behind every sound",
                     font=("Arial", 14), text_color=COLORS["muted"]).grid(row=1, column=0, sticky="w", pady=(4, 0))
        ctk.CTkLabel(header, text="AI POWERED  •  AUDIO ANALYSIS", font=("Arial", 10, "bold"),
                     text_color=COLORS["accent2"], fg_color=COLORS["card"], corner_radius=20,
                     padx=14, pady=8).grid(row=0, column=1, rowspan=2, padx=(10, 0))

        self.upload_card = ctk.CTkFrame(self, fg_color=COLORS["card"], corner_radius=22,
                                        border_width=1, border_color="#263653")
        self.upload_card.grid(row=1, column=0, padx=34, pady=10, sticky="ew")
        self.upload_card.grid_columnconfigure(0, weight=1)
        ctk.CTkLabel(self.upload_card, text="ADD YOUR TRACK", font=("Arial", 12, "bold"),
                     text_color=COLORS["accent2"]).pack(pady=(18, 5))
        ctk.CTkLabel(self.upload_card, text="Choose a song to listen and analyze",
                     font=("Arial", 19, "bold"), text_color=COLORS["text"]).pack(pady=(0, 7))
        self.file_label = ctk.CTkLabel(self.upload_card, text="No audio selected yet",
                                       text_color=COLORS["muted"], wraplength=760,
                                       font=("Arial", 13))
        self.file_label.pack(pady=(0, 10))
        self.select_button = ctk.CTkButton(self.upload_card, text="＋  Choose audio file",
                                           command=self.select_file, height=42, width=190,
                                           corner_radius=13, fg_color="#6557D9",
                                           hover_color="#7869ED", font=("Arial", 13, "bold"))
        self.select_button.pack(pady=(0, 19))

        self.player_card = ctk.CTkFrame(self, fg_color=COLORS["card_alt"], corner_radius=20,
                                        border_width=1, border_color="#2C3B5A")
        self.player_card.grid(row=2, column=0, padx=34, pady=9, sticky="ew")
        self.player_card.grid_columnconfigure(1, weight=1)
        ctk.CTkLabel(self.player_card, text="♫", font=("Arial", 34, "bold"),
                     text_color=COLORS["accent"]).grid(row=0, column=0, rowspan=3, padx=(20, 15), pady=15)
        ctk.CTkLabel(self.player_card, text="NOW PLAYING", font=("Arial", 10, "bold"),
                     text_color=COLORS["accent2"]).grid(row=0, column=1, sticky="w", pady=(14, 0))
        self.player_track_label = ctk.CTkLabel(self.player_card, text="Select a track to start listening",
                                               font=("Arial", 14, "bold"), text_color=COLORS["text"],
                                               anchor="w")
        self.player_track_label.grid(row=1, column=1, sticky="ew", pady=(2, 4))
        self.player_progress = ctk.CTkProgressBar(self.player_card, height=7,
                                                  progress_color=COLORS["accent2"],
                                                  fg_color="#34415B")
        self.player_progress.grid(row=2, column=1, sticky="ew", pady=(2, 0))
        self.player_progress.set(0)
        self.player_time_label = ctk.CTkLabel(self.player_card, text="00:00  /  00:00",
                                              font=("Arial", 10), text_color=COLORS["muted"])
        self.player_time_label.grid(row=3, column=1, sticky="w", pady=(3, 12))
        controls = ctk.CTkFrame(self.player_card, fg_color="transparent")
        controls.grid(row=0, column=2, rowspan=4, padx=18)
        self.play_button = ctk.CTkButton(controls, text="▶  Play", width=100, height=36,
                                         corner_radius=12, command=self.play_audio,
                                         fg_color="#6557D9", hover_color="#7869ED")
        self.play_button.pack(pady=(4, 6))
        self.pause_button = ctk.CTkButton(controls, text="Ⅱ  Pause", width=100, height=32,
                                          corner_radius=11, command=self.pause_audio,
                                          fg_color="#34415B", hover_color="#435372")
        self.pause_button.pack(pady=3)
        self.stop_button = ctk.CTkButton(controls, text="■  Stop", width=100, height=32,
                                         corner_radius=11, command=self.stop_audio,
                                         fg_color="#34415B", hover_color="#435372")
        self.stop_button.pack(pady=(3, 5))

        self.analyze_button = ctk.CTkButton(self, text="✦   ANALYZE MOOD", command=self.start_analysis,
                                            height=48, font=("Arial", 16, "bold"), corner_radius=14,
                                            fg_color="#6557D9", hover_color="#7869ED")
        self.analyze_button.grid(row=3, column=0, padx=34, pady=(8, 8), sticky="ew")
        self.progress = ctk.CTkProgressBar(self, height=7, progress_color=COLORS["accent2"])
        self.progress.grid(row=4, column=0, padx=34, pady=(2, 3), sticky="ew")
        self.progress.set(0)
        self.status = ctk.CTkLabel(self, text="Loading AI model...", text_color=COLORS["muted"],
                                   font=("Arial", 11))
        self.status.grid(row=5, column=0, pady=(0, 5))

        self.result_card = ctk.CTkFrame(self, fg_color=COLORS["card"], corner_radius=22,
                                        border_width=1, border_color="#263653")
        self.result_card.grid(row=6, column=0, padx=34, pady=(4, 20), sticky="nsew")
        self.result_card.grid_columnconfigure(0, weight=1)
        ctk.CTkLabel(self.result_card, text="YOUR MUSIC'S MOOD", font=("Arial", 12, "bold"),
                     text_color=COLORS["accent2"]).pack(pady=(17, 4))
        self.mood_label = ctk.CTkLabel(self.result_card, text="Awaiting analysis",
                                       font=("Arial", 27, "bold"), text_color=COLORS["accent"])
        self.mood_label.pack(pady=(5, 3))
        self.description_label = ctk.CTkLabel(self.result_card,
            text="Choose a song, listen to it, then discover its emotional profile.",
            font=("Arial", 12), text_color=COLORS["muted"], wraplength=760)
        self.description_label.pack(pady=(0, 12))
        metrics = ctk.CTkFrame(self.result_card, fg_color="transparent")
        metrics.pack(fill="x", padx=50, pady=(0, 4))
        metrics.grid_columnconfigure(0, weight=1)
        self.valence_label = ctk.CTkLabel(metrics, text="VALENCE     — / 9",
                                          font=("Arial", 12, "bold"), text_color=COLORS["text"])
        self.valence_label.grid(row=0, column=0, sticky="w", pady=(3, 2))
        self.valence_bar = ctk.CTkProgressBar(metrics, height=9, progress_color=COLORS["accent"])
        self.valence_bar.grid(row=1, column=0, sticky="ew", pady=(0, 9))
        self.valence_bar.set(0)
        self.arousal_label = ctk.CTkLabel(metrics, text="AROUSAL     — / 9",
                                          font=("Arial", 12, "bold"), text_color=COLORS["text"])
        self.arousal_label.grid(row=2, column=0, sticky="w", pady=(0, 2))
        self.arousal_bar = ctk.CTkProgressBar(metrics, height=9, progress_color=COLORS["accent2"])
        self.arousal_bar.grid(row=3, column=0, sticky="ew", pady=(0, 8))
        self.arousal_bar.set(0)
        ctk.CTkLabel(self.result_card,
            text="Valence = emotional positivity     •     Arousal = energy / intensity\n"
                 "Estimates use the DEAM 1–9 annotation scale; mood names are derived at threshold 5.",
            font=("Arial", 10), text_color=COLORS["muted"], justify="center").pack(pady=(5, 14))

    @staticmethod
    def format_time(seconds):
        seconds = max(0, int(seconds))
        return f"{seconds // 60:02d}:{seconds % 60:02d}"

    def get_audio_duration(self, path):
        if MutagenFile is None:
            return 0.0
        try:
            audio = MutagenFile(str(path))
            return float(audio.info.length) if audio and audio.info else 0.0
        except Exception:
            return 0.0

    def play_audio(self):
        if self.audio_path is None:
            messagebox.showinfo("Choose a track", "Please choose an audio file first.")
            return
        if not self.playback_available:
            messagebox.showerror("Audio player unavailable",
                "Install the audio player packages with:\npython -m pip install pygame mutagen")
            return
        try:
            if self.playback_paused:
                pygame.mixer.music.unpause()
                self.playback_started_at = time.monotonic() - self.playback_elapsed_before_pause
                self.playback_paused = False
                self.playback_active = True
            else:
                pygame.mixer.music.stop()
                pygame.mixer.music.load(str(self.audio_path))
                pygame.mixer.music.play()
                self.playback_duration = self.get_audio_duration(self.audio_path)
                self.playback_started_at = time.monotonic()
                self.playback_elapsed_before_pause = 0.0
                self.playback_active = True
            self.player_track_label.configure(text=self.audio_path.name)
            self.play_button.configure(text="↻  Restart")
            self.status.configure(text="Playing audio", text_color=COLORS["success"])
            self.update_playback_progress()
        except Exception as exc:
            self.playback_active = False
            messagebox.showerror("Playback error",
                f"This audio format could not be played by the installed audio backend.\n\n{exc}\n\n"
                "Try MP3 or WAV if this file is M4A.")

    def pause_audio(self):
        if not self.playback_available or not self.playback_active or self.playback_paused:
            return
        try:
            self.playback_elapsed_before_pause = max(0.0, time.monotonic() - self.playback_started_at)
            pygame.mixer.music.pause()
            self.playback_paused = True
            self.status.configure(text="Playback paused", text_color=COLORS["muted"])
        except Exception as exc:
            messagebox.showerror("Playback error", str(exc))

    def stop_audio(self):
        if self.playback_available:
            try:
                pygame.mixer.music.stop()
            except Exception:
                pass
        self.playback_active = False
        self.playback_paused = False
        self.playback_elapsed_before_pause = 0.0
        self.player_progress.set(0)
        self.player_time_label.configure(text=f"00:00  /  {self.format_time(self.playback_duration)}")
        self.play_button.configure(text="▶  Play")

    def update_playback_progress(self):
        if not self.playback_active or self.playback_paused or self.closing:
            return
        if not self.playback_available:
            return
        try:
            if not pygame.mixer.music.get_busy():
                self.playback_active = False
                self.playback_paused = False
                self.play_button.configure(text="▶  Play")
                return
            elapsed = max(0.0, time.monotonic() - self.playback_started_at)
            if self.playback_duration > 0:
                self.player_progress.set(min(1.0, elapsed / self.playback_duration))
                self.player_time_label.configure(
                    text=f"{self.format_time(elapsed)}  /  {self.format_time(self.playback_duration)}")
            else:
                self.player_time_label.configure(text=f"{self.format_time(elapsed)}  /  --:--")
            self.after(250, self.update_playback_progress)
        except Exception:
            self.playback_active = False

    def load_model(self):
        try:
            if not MODEL_PATH.is_file():
                raise FileNotFoundError(
                    f"Model file not found:\n{MODEL_PATH}\n\n"
                    "Place music_mood_model.joblib inside the models folder."
                )

            loaded = joblib.load(MODEL_PATH)
            if not isinstance(loaded, dict):
                raise ValueError("Invalid model file: expected a dictionary.")
            if "model" not in loaded or "features" not in loaded:
                raise ValueError("Invalid model file: 'model' or 'features' is missing.")

            features = loaded["features"]
            if len(features) != 260 or len(set(features)) != 260:
                raise ValueError("Model must contain exactly 260 unique input features.")

            self.model_data = loaded
            self.status.configure(text="Model loaded successfully", text_color=COLORS["success"])
        except Exception as exc:
            self.model_data = None
            self.status.configure(text="Model loading failed", text_color="#F28B82")
            messagebox.showerror("Model Error", str(exc))

    def select_file(self):
        if self.analysis_running:
            return

        path = filedialog.askopenfilename(
            title="Select an audio file",
            filetypes=[
                ("Supported audio", "*.wav *.mp3 *.flac *.ogg *.m4a"),
                ("All files", "*.*"),
            ],
        )
        if not path:
            return

        selected = Path(path)
        if selected.suffix.lower() not in SUPPORTED_EXTENSIONS:
            messagebox.showwarning("Unsupported format", "Please choose WAV, MP3, FLAC, OGG, or M4A.")
            return

        self.stop_audio()
        self.audio_path = selected
        self.player_track_label.configure(text=selected.name)
        self.playback_duration = self.get_audio_duration(selected)
        self.player_time_label.configure(text=f"00:00  /  {self.format_time(self.playback_duration) if self.playback_duration else '--:--'}")
        self.file_label.configure(text=selected.name, text_color=COLORS["text"])
        self.reset_result()
        self.progress.set(0)
        self.status.configure(text="Audio file selected", text_color=COLORS["muted"])

    def reset_result(self):
        self.mood_label.configure(text="Awaiting analysis")
        self.description_label.configure(text="Press Analyze Music to estimate the emotional dimensions.")
        self.valence_label.configure(text="Valence: —")
        self.arousal_label.configure(text="Arousal: —")
        self.valence_bar.set(0)
        self.arousal_bar.set(0)

    def start_analysis(self):
        if self.analysis_running:
            return
        if self.audio_path is None:
            messagebox.showwarning("No file selected", "Please select an audio file first.")
            return
        if self.model_data is None:
            messagebox.showerror("Model unavailable", "The model could not be loaded. Check the models folder.")
            return
        if not self.audio_path.is_file():
            messagebox.showerror("File not found", "The selected audio file no longer exists.")
            return

        self.analysis_running = True
        self.analyze_button.configure(state="disabled")
        self.select_button.configure(state="disabled")
        self.progress.configure(mode="indeterminate")
        self.progress.start()
        self.status.configure(text="Extracting audio features and analyzing...", text_color=COLORS["warning"])

        worker = threading.Thread(
            target=self.analyze_audio,
            args=(self.audio_path,),
            daemon=True,
        )
        worker.start()

    def extract_features(self, audio_path):
        # Do not change these feature definitions/order without retraining the model.
        df_base = self.smile_base.process_file(str(audio_path))
        df_delta = self.smile_delta.process_file(str(audio_path))

        stats = {}
        for frame in (df_base, df_delta):
            for col in frame.columns:
                name = col.replace("mfcc_sma", "pcm_fftMag_mfcc_sma")
                stats[name + "_stddev"] = frame[col].std()
                stats[name + "_amean"] = frame[col].mean()

        result = pd.DataFrame([stats])
        expected = self.model_data["features"]

        missing = [feature for feature in expected if feature not in result.columns]
        extra = [feature for feature in result.columns if feature not in expected]
        if missing or extra:
            raise ValueError(
                "Extracted features do not match the model input.\n"
                f"Missing: {len(missing)} | Extra: {len(extra)}\n"
                "This usually indicates a difference in feature extraction configuration."
            )

        result = result[expected]
        if result.shape != (1, 260):
            raise ValueError(f"Unexpected feature matrix shape: {result.shape}; expected (1, 260).")
        if not np.isfinite(result.to_numpy(dtype=float)).all():
            raise ValueError("Audio feature extraction produced NaN or infinite values.")
        return result

    def analyze_audio(self, audio_path):
        try:
            features = self.extract_features(audio_path)
            prediction = np.asarray(self.model_data["model"].predict(features), dtype=float)

            if prediction.ndim != 2 or prediction.shape[0] != 1 or prediction.shape[1] < 2:
                raise ValueError(f"Unexpected model output shape: {prediction.shape}")

            valence, arousal = map(float, prediction[0, :2])
            if not np.isfinite([valence, arousal]).all():
                raise ValueError("The model returned an invalid prediction (NaN or infinity).")

            self.after(0, lambda: self.show_result(valence, arousal))
        except Exception as exc:
            error_text = f"{type(exc).__name__}: {exc}"
            try:
                self.after(0, lambda msg=error_text: self.show_error(msg))
            except tk.TclError:
                pass

    @staticmethod
    def classify_mood(valence, arousal):
        high_valence = valence >= 5
        high_arousal = arousal >= 5
        if high_valence and high_arousal:
            return "Happy / Energetic", "Positive valence with high energy."
        if high_valence and not high_arousal:
            return "Calm / Pleasant", "Positive valence with relatively low energy."
        if not high_valence and high_arousal:
            return "Angry / Tense", "Negative valence with relatively high energy."
        return "Sad / Melancholic", "Negative valence with relatively low energy."

    def show_result(self, valence, arousal):
        mood, description = self.classify_mood(valence, arousal)
        self.mood_label.configure(text=mood)
        self.description_label.configure(text=description)
        self.valence_label.configure(text=f"Valence: {valence:.2f} / 9")
        self.arousal_label.configure(text=f"Arousal: {arousal:.2f} / 9")

        # Progress bars are a visual aid only; predictions are not modified.
        self.valence_bar.set(float(np.clip(valence / 9.0, 0.0, 1.0)))
        self.arousal_bar.set(float(np.clip(arousal / 9.0, 0.0, 1.0)))

        self.finish_analysis("Analysis completed", COLORS["success"], 1)

    def show_error(self, error):
        self.finish_analysis("Analysis failed", "#F28B82", 0)
        messagebox.showerror("Analysis Error", error)

    def finish_analysis(self, status_text, status_color, progress_value):
        self.progress.stop()
        self.progress.configure(mode="determinate")
        self.progress.set(progress_value)
        self.status.configure(text=status_text, text_color=status_color)
        self.analysis_running = False
        self.analyze_button.configure(state="normal")
        self.select_button.configure(state="normal")

    def on_close(self):
        self.closing = True
        if self.playback_available:
            try:
                pygame.mixer.music.stop()
                pygame.mixer.quit()
            except Exception:
                pass
        self.destroy()


if __name__ == "__main__":
    app = MusicMoodApp()
    app.mainloop()
