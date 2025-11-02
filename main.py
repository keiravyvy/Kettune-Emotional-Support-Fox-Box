"""
Emotion-Responsive Fox Animation Mobile App
Requirements:
- pip install kivy
- pip install librosa
- pip install numpy
- pip install sounddevice
- pip install scipy
- pip install Pillow

Place your GIF files in an 'animations' folder:
- animations/happy_fox.gif (dancing fox)
- animations/sad_fox.gif (listening fox)
- animations/angry_fox.gif (scared fox covering ears)
- animations/neutral_fox.gif (sleeping fox)

Note: GIFs will be converted to PNG sequences for display
"""

from kivy.app import App
from kivy.uix.boxlayout import BoxLayout
from kivy.uix.button import Button
from kivy.uix.label import Label
from kivy.uix.image import Image
from kivy.clock import Clock
from kivy.core.window import Window
from kivy.graphics.texture import Texture
import sounddevice as sd
import numpy as np
import librosa
import sqlite3
import threading
import os
from datetime import datetime
from PIL import Image as PILImage
import io

# Database setup
class AnimationDatabase:
    def __init__(self, db_name="fox_animations.db"):
        self.db_name = db_name
        self.init_database()
    
    def init_database(self):
        """Initialize the database with animation paths"""
        conn = sqlite3.connect(self.db_name)
        cursor = conn.cursor()
        
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS animations (
                id INTEGER PRIMARY KEY,
                emotion TEXT UNIQUE,
                file_path TEXT,
                description TEXT,
                last_used TIMESTAMP
            )
        ''')
        
        # Insert default animation paths
        animations = [
            ('happy', 'animations/happy_fox.gif', 'Dancing fox'),
            ('sad', 'animations/sad_fox.gif', 'Listening fox'),
            ('angry', 'animations/angry_fox.gif', 'Scared fox covering ears'),
            ('neutral', 'animations/neutral_fox.gif', 'Sleeping fox')
        ]
        
        cursor.executemany('''
            INSERT OR IGNORE INTO animations (emotion, file_path, description)
            VALUES (?, ?, ?)
        ''', animations)
        
        conn.commit()
        conn.close()
    
    def get_animation_path(self, emotion):
        """Retrieve animation path for a given emotion"""
        conn = sqlite3.connect(self.db_name)
        cursor = conn.cursor()
        
        cursor.execute('''
            SELECT file_path FROM animations WHERE emotion = ?
        ''', (emotion,))
        
        result = cursor.fetchone()
        
        # Update last used timestamp
        cursor.execute('''
            UPDATE animations SET last_used = ? WHERE emotion = ?
        ''', (datetime.now(), emotion))
        
        conn.commit()
        conn.close()
        
        return result[0] if result else None
    
    def update_animation_path(self, emotion, new_path):
        """Update animation path for a specific emotion"""
        conn = sqlite3.connect(self.db_name)
        cursor = conn.cursor()
        
        cursor.execute('''
            UPDATE animations SET file_path = ? WHERE emotion = ?
        ''', (new_path, emotion))
        
        conn.commit()
        conn.close()


class EmotionDetector:
    """Emotion detector with baseline calibration"""
    
    def __init__(self):
        self.sample_rate = 22050
        self.baseline = None
        self.is_calibrated = False
    def set_baseline(self, audio_data):
        """Set baseline features from neutral speech (calibration)"""
        features = self.extract_features(audio_data)
        
        if features:
            self.baseline = features
            self.is_calibrated = True
            print("=" * 50)
            print("BASELINE CALIBRATED!")
            print(f"Baseline Energy: {features['rms_mean']:.4f}")
            print(f"Baseline ZCR: {features['zcr_mean']:.4f}")
            print(f"Baseline Brightness: {features['spectral_centroid_mean']:.1f}")
            print(f"Baseline Pitch: {features['pitch_mean']:.1f}")
            print("=" * 50)
        else:
            print("Failed to calibrate baseline")
    
    def reset_baseline(self):
        """Reset calibration"""
        self.baseline = None
        self.is_calibrated = False
    
    def extract_features(self, audio_data):
        """Extract audio features for emotion detection"""
        try:
            # Ensure audio is float32
            audio = audio_data.astype(np.float32).flatten()
            
            # Extract features
            # 1. Zero crossing rate (indicates emotion intensity and roughness)
            zcr = librosa.feature.zero_crossing_rate(audio)[0]
            zcr_mean = np.mean(zcr)
            zcr_std = np.std(zcr)  # Variation helps detect anger
            
            # 2. Spectral centroid (brightness/energy)
            spectral_centroids = librosa.feature.spectral_centroid(
                y=audio, sr=self.sample_rate
            )[0]
            spectral_centroid_mean = np.mean(spectral_centroids)
            spectral_centroid_std = np.std(spectral_centroids)
            
            # 3. MFCC (timbre characteristics)
            mfccs = librosa.feature.mfcc(y=audio, sr=self.sample_rate, n_mfcc=13)
            mfcc_mean = np.mean(mfccs, axis=1)
            mfcc_std = np.std(mfccs, axis=1)
            
            # 4. Energy/RMS
            rms = librosa.feature.rms(y=audio)[0]
            rms_mean = np.mean(rms)
            rms_std = np.std(rms)  # Variation helps detect sobbing
            
            # 5. Spectral rolloff (helps detect harsh/rough voice)
            rolloff = librosa.feature.spectral_rolloff(y=audio, sr=self.sample_rate)[0]
            rolloff_mean = np.mean(rolloff)
            
            # 6. Spectral flux (change between frames - high for sobbing/anger)
            spectral_flux = np.sqrt(np.sum(np.diff(np.abs(librosa.stft(audio)), axis=1)**2, axis=0))
            flux_mean = np.mean(spectral_flux)
            
            # 7. Pitch detection for voice quality
            pitches, magnitudes = librosa.piptrack(y=audio, sr=self.sample_rate)
            pitch_values = []
            for t in range(pitches.shape[1]):
                index = magnitudes[:, t].argmax()
                pitch = pitches[index, t]
                if pitch > 0:
                    pitch_values.append(pitch)
            
            pitch_mean = np.mean(pitch_values) if pitch_values else 0
            pitch_std = np.std(pitch_values) if len(pitch_values) > 1 else 0
            
            return {
                'zcr_mean': zcr_mean,
                'zcr_std': zcr_std,
                'spectral_centroid_mean': spectral_centroid_mean,
                'spectral_centroid_std': spectral_centroid_std,
                'mfcc_mean': mfcc_mean,
                'mfcc_std': mfcc_std,
                'rms_mean': rms_mean,
                'rms_std': rms_std,
                'rolloff_mean': rolloff_mean,
                'flux_mean': flux_mean,
                'pitch_mean': pitch_mean,
                'pitch_std': pitch_std
            }
        except Exception as e:
            print(f"Feature extraction error: {e}")
            import traceback
            traceback.print_exc()
            return None
        """Extract audio features for emotion detection"""
        try:
            # Ensure audio is float32
            audio = audio_data.astype(np.float32).flatten()
            
            # Extract features
            # 1. Zero crossing rate (indicates emotion intensity and roughness)
            zcr = librosa.feature.zero_crossing_rate(audio)[0]
            zcr_mean = np.mean(zcr)
            zcr_std = np.std(zcr)  # Variation helps detect anger
            
            # 2. Spectral centroid (brightness/energy)
            spectral_centroids = librosa.feature.spectral_centroid(
                y=audio, sr=self.sample_rate
            )[0]
            spectral_centroid_mean = np.mean(spectral_centroids)
            spectral_centroid_std = np.std(spectral_centroids)
            
            # 3. MFCC (timbre characteristics)
            mfccs = librosa.feature.mfcc(y=audio, sr=self.sample_rate, n_mfcc=13)
            mfcc_mean = np.mean(mfccs, axis=1)
            mfcc_std = np.std(mfccs, axis=1)
            
            # 4. Energy/RMS
            rms = librosa.feature.rms(y=audio)[0]
            rms_mean = np.mean(rms)
            rms_std = np.std(rms)  # Variation helps detect sobbing
            
            # 5. Spectral rolloff (helps detect harsh/rough voice)
            rolloff = librosa.feature.spectral_rolloff(y=audio, sr=self.sample_rate)[0]
            rolloff_mean = np.mean(rolloff)
            
            # 6. Spectral flux (change between frames - high for sobbing/anger)
            spectral_flux = np.sqrt(np.sum(np.diff(np.abs(librosa.stft(audio)), axis=1)**2, axis=0))
            flux_mean = np.mean(spectral_flux)
            
            # 7. Pitch detection for voice quality
            pitches, magnitudes = librosa.piptrack(y=audio, sr=self.sample_rate)
            pitch_values = []
            for t in range(pitches.shape[1]):
                index = magnitudes[:, t].argmax()
                pitch = pitches[index, t]
                if pitch > 0:
                    pitch_values.append(pitch)
            
            pitch_mean = np.mean(pitch_values) if pitch_values else 0
            pitch_std = np.std(pitch_values) if len(pitch_values) > 1 else 0
            
            return {
                'zcr_mean': zcr_mean,
                'zcr_std': zcr_std,
                'spectral_centroid_mean': spectral_centroid_mean,
                'spectral_centroid_std': spectral_centroid_std,
                'mfcc_mean': mfcc_mean,
                'mfcc_std': mfcc_std,
                'rms_mean': rms_mean,
                'rms_std': rms_std,
                'rolloff_mean': rolloff_mean,
                'flux_mean': flux_mean,
                'pitch_mean': pitch_mean,
                'pitch_std': pitch_std
            }
        except Exception as e:
            print(f"Feature extraction error: {e}")
            import traceback
            traceback.print_exc()
            return None
    
    def detect_emotion(self, audio_data):
        """
        Detect emotion based on deviation from baseline
        Returns: 'happy', 'sad', 'angry', or 'neutral'
        """
        if not self.is_calibrated:
            return 'neutral'
        
        features = self.extract_features(audio_data)
        
        if features is None:
            return 'neutral'
        
        # Calculate deviations from baseline
        energy_delta = features['rms_mean'] - self.baseline['rms_mean']
        energy_var_delta = features['rms_std'] - self.baseline['rms_std']
        zcr_delta = features['zcr_mean'] - self.baseline['zcr_mean']
        zcr_var_delta = features['zcr_std'] - self.baseline['zcr_std']
        brightness_delta = features['spectral_centroid_mean'] - self.baseline['spectral_centroid_mean']
        pitch_delta = features['pitch_mean'] - self.baseline['pitch_mean']
        pitch_var_delta = features['pitch_std'] - self.baseline['pitch_std']
        flux_current = features['flux_mean']
        rolloff_current = features['rolloff_mean']
        
        # Print deviations
        print(f"\n--- Deviations from Baseline ---")
        print(f"Energy Δ: {energy_delta:+.4f}, Var Δ: {energy_var_delta:+.4f}")
        print(f"ZCR Δ: {zcr_delta:+.4f}, ZCR Var Δ: {zcr_var_delta:+.4f}")
        print(f"Brightness Δ: {brightness_delta:+.1f}")
        print(f"Pitch Δ: {pitch_delta:+.1f}, Pitch Var Δ: {pitch_var_delta:+.1f}")
        print(f"Flux: {flux_current:.4f}, Rolloff: {rolloff_current:.1f}")
        
        # SADNESS DETECTION
        # Indicators: Lower energy, irregular patterns (sobbing), lower pitch
        if energy_delta < -0.01:  # Energy dropped
            if energy_var_delta > 0.015 or flux_current > 0.4:  # Irregular (sobbing)
                print("→ SAD: Low energy + irregular pattern")
                return 'sad'
            if pitch_var_delta > 15:  # Voice breaking/wavering
                print("→ SAD: Low energy + wavering voice")
                return 'sad'
        
        # Very irregular energy (crying/sobbing)
        if energy_var_delta > 0.02:
            if flux_current > 0.3:
                print("→ SAD: Sobbing pattern detected")
                return 'sad'
        
        # ANGER DETECTION
        # Indicators: Higher energy, rough voice (high ZCR), harsh/strained
        if energy_delta > 0.015:  # Energy increased significantly
            if zcr_delta > 0.03 or zcr_var_delta > 0.03:  # Voice became rough
                print("→ ANGRY: High energy + rough voice")
                return 'angry'
            if rolloff_current > self.baseline['rolloff_mean'] * 1.2:  # Harsh
                print("→ ANGRY: High energy + harsh sound")
                return 'angry'
        
        # Rough/strained voice even without huge energy increase
        if zcr_delta > 0.04:  # Voice became much rougher
            if brightness_delta > 300:  # Harsh/strained
                print("→ ANGRY: Rough + strained voice")
                return 'angry'
        
        # Very rough with variation (shouting)
        if zcr_var_delta > 0.04:
            if energy_delta > 0.01:
                print("→ ANGRY: Shouting detected")
                return 'angry'
        
        # HAPPINESS DETECTION
        # Indicators: Moderate energy increase, brighter, smooth, higher pitch
        if energy_delta > 0.01 and energy_delta < 0.03:  # Moderate increase
            if brightness_delta > 200:  # Brighter
                if zcr_var_delta < 0.02:  # Smooth (not rough)
                    print("→ HAPPY: Energetic + bright + smooth")
                    return 'happy'
        
        # Brighter and smoother voice
        if brightness_delta > 250:
            if zcr_delta < 0.02:  # Not rough
                if energy_delta > -0.005:  # Not sad-level low
                    print("→ HAPPY: Bright + smooth voice")
                    return 'happy'
        
        # Higher pitch with positive energy (excited/happy)
        if pitch_delta > 20:
            if energy_delta > 0.005:
                if zcr_var_delta < 0.03:  # Smooth
                    print("→ HAPPY: Higher pitch + energetic")
                    return 'happy'
        
        # DEFAULT: NEUTRAL (within normal variation)
        print("→ NEUTRAL: Within normal range")
        return 'neutral'


class FoxAnimationApp(App):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.db = AnimationDatabase()
        self.detector = EmotionDetector()
        self.is_listening = False
        self.current_emotion = 'neutral'
        self.audio_stream = None
        self.gif_frames = {}  # Store GIF frames for each emotion
        self.current_frame_index = 0
        self.animation_event = None
        
    def build(self):
        Window.clearcolor = (0.95, 0.95, 1, 1)
        
        # Load all GIF animations into memory
        self.load_all_gifs()
        
        # Main layout
        layout = BoxLayout(orientation='vertical', padding=20, spacing=10)
        
        # Title
        title = Label(
            text='Emotion Fox',
            size_hint=(1, 0.1),
            font_size='24sp',
            color=(0.2, 0.2, 0.6, 1)
        )
        layout.add_widget(title)
        
        # Animation display
        self.animation_image = Image(
            size_hint=(1, 0.6),
            allow_stretch=True,
            keep_ratio=True
        )
        layout.add_widget(self.animation_image)
        
        # Set initial emotion display
        Clock.schedule_once(lambda dt: self.update_emotion('neutral'), 0.1)
        
        # Emotion label
        self.emotion_label = Label(
            text='Emotion: Neutral (Sleeping)',
            size_hint=(1, 0.1),
            font_size='18sp',
            color=(0.3, 0.3, 0.3, 1)
        )
        layout.add_widget(self.emotion_label)
        
        # Control button
        self.control_btn = Button(
            text='Start Listening',
            size_hint=(1, 0.15),
            background_color=(0.3, 0.7, 0.3, 1),
            font_size='18sp'
        )
        self.control_btn.bind(on_press=self.toggle_listening)
        layout.add_widget(self.control_btn)
        
        # Status label
        self.status_label = Label(
            text='Ready to listen',
            size_hint=(1, 0.05),
            font_size='14sp',
            color=(0.5, 0.5, 0.5, 1)
        )
        layout.add_widget(self.status_label)
        
        return layout
    
    def load_all_gifs(self):
        """Load all GIF animations and extract frames"""
        emotions = ['happy', 'sad', 'angry', 'neutral']
        
        for emotion in emotions:
            anim_path = self.db.get_animation_path(emotion)
            
            if anim_path and os.path.exists(anim_path):
                try:
                    print(f"Loading {emotion} animation from: {anim_path}")
                    self.gif_frames[emotion] = self.load_gif_frames(anim_path)
                    print(f"Successfully loaded {len(self.gif_frames[emotion])} frames for {emotion}")
                except Exception as e:
                    print(f"Error loading {emotion} GIF: {e}")
                    self.gif_frames[emotion] = []
            else:
                print(f"Animation file not found for {emotion}: {anim_path}")
                self.gif_frames[emotion] = []
    
    def load_gif_frames(self, gif_path):
        """Extract all frames from a GIF file"""
        frames = []
        
        try:
            gif = PILImage.open(gif_path)
            
            # Extract all frames
            for frame_num in range(gif.n_frames):
                gif.seek(frame_num)
                frame = gif.convert('RGBA')
                
                # Convert PIL image to Kivy texture
                frame_data = frame.tobytes()
                texture = Texture.create(size=(frame.width, frame.height), colorfmt='rgba')
                texture.blit_buffer(frame_data, colorfmt='rgba', bufferfmt='ubyte')
                texture.flip_vertical()
                
                frames.append(texture)
            
            return frames
            
        except Exception as e:
            print(f"Error extracting frames from {gif_path}: {e}")
            return []
    
    def animate_gif(self, dt):
        """Update the current frame of the animated GIF"""
        emotion = self.current_emotion
        
        if emotion in self.gif_frames and len(self.gif_frames[emotion]) > 0:
            frames = self.gif_frames[emotion]
            self.animation_image.texture = frames[self.current_frame_index]
            
            # Move to next frame
            self.current_frame_index = (self.current_frame_index + 1) % len(frames)
        else:
            # No frames available
            self.status_label.text = f'No animation available for {emotion}'
    
    def toggle_listening(self, instance):
        """Start or stop listening to audio"""
        if not self.is_listening:
            self.start_listening()
        else:
            self.stop_listening()
    
    def start_listening(self):
        """Start audio capture and emotion detection"""
        self.is_listening = True
        self.control_btn.text = 'Stop Listening'
        self.control_btn.background_color = (0.8, 0.3, 0.3, 1)
        self.status_label.text = 'Calibrating... Speak normally for 3 seconds'
        
        # Reset baseline
        self.detector.reset_baseline()
        
        # Start audio processing thread
        self.listen_thread = threading.Thread(target=self.audio_loop, daemon=True)
        self.listen_thread.start()
    
    def stop_listening(self):
        """Stop audio capture"""
        self.is_listening = False
        self.control_btn.text = 'Start Listening'
        self.control_btn.background_color = (0.3, 0.7, 0.3, 1)
        self.status_label.text = 'Stopped'
        self.update_emotion('neutral')
    
    def audio_loop(self):
        """Continuous audio capture and emotion detection"""
        sample_rate = 22050
        
        try:
            # CALIBRATION PHASE: Record 3 seconds for baseline
            print("\n" + "="*50)
            print("CALIBRATION: Recording baseline (3 seconds)...")
            print("Please speak normally in your neutral voice")
            print("="*50)
            
            calibration_audio = sd.rec(
                int(3 * sample_rate),
                samplerate=sample_rate,
                channels=1,
                dtype='float32'
            )
            sd.wait()
            
            # Set baseline from calibration audio
            self.detector.set_baseline(calibration_audio)
            
            # Update UI
            Clock.schedule_once(lambda dt: self.update_status('Calibrated! Now detecting emotions...'))
            
            # DETECTION PHASE: Analyze 1-second chunks
            chunk_duration = 1
            
            while self.is_listening:
                # Record audio chunk
                audio_data = sd.rec(
                    int(chunk_duration * sample_rate),
                    samplerate=sample_rate,
                    channels=1,
                    dtype='float32'
                )
                sd.wait()
                
                if not self.is_listening:
                    break
                
                # Check if audio has sufficient volume
                if np.max(np.abs(audio_data)) < 0.001:
                    print("Audio too quiet, skipping...")
                    continue
                
                # Detect emotion
                try:
                    emotion = self.detector.detect_emotion(audio_data)
                    
                    # Update UI on main thread
                    Clock.schedule_once(lambda dt, e=emotion: self.update_emotion(e))
                except Exception as e:
                    print(f"Emotion detection error: {e}")
                    import traceback
                    traceback.print_exc()
                
        except Exception as e:
            print(f"Audio loop error: {e}")
            import traceback
            traceback.print_exc()
            Clock.schedule_once(lambda dt: self.stop_listening())
    
    def update_status(self, message):
        """Update status label"""
        self.status_label.text = message
    
    def update_emotion(self, emotion):
        """Update the displayed animation based on detected emotion"""
        self.current_emotion = emotion
        self.current_frame_index = 0  # Reset to first frame
        
        print(f"Updating to emotion: {emotion}")
        
        # Stop previous animation
        if self.animation_event:
            self.animation_event.cancel()
        
        # Check if we have frames for this emotion
        if emotion in self.gif_frames and len(self.gif_frames[emotion]) > 0:
            # Start animating at 10 FPS (adjust as needed)
            self.animation_event = Clock.schedule_interval(self.animate_gif, 1.0/10.0)
            self.status_label.text = f'Showing: {emotion}'
        else:
            anim_path = self.db.get_animation_path(emotion)
            self.status_label.text = f'Missing animation: {anim_path}'
            self.animation_image.texture = None
        
        # Update emotion descriptions
        emotion_descriptions = {
            'happy': 'Happy (Dancing)',
            'sad': 'Sad (Listening)',
            'angry': 'Angry (Scared)',
            'neutral': 'Neutral (Sleeping)'
        }
        
        self.emotion_label.text = f"Emotion: {emotion_descriptions.get(emotion, emotion)}"
    
    def on_stop(self):
        """Clean up when app closes"""
        self.is_listening = False
        if self.animation_event:
            self.animation_event.cancel()
        if hasattr(self, 'audio_stream') and self.audio_stream:
            self.audio_stream.stop()
            self.audio_stream.close()


if __name__ == '__main__':
    FoxAnimationApp().run()