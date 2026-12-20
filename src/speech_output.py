"""Optional offline text-to-speech output."""
class SpeechOutput:
    def __init__(self, enabled=False):
        self.engine = None
        if enabled:
            try:
                import pyttsx3
                self.engine = pyttsx3.init()
            except Exception as exc:
                print(f"Speech output could not be initialized: {exc}")

    def say(self, text):
        if self.engine and text:
            self.engine.say(text)
            self.engine.runAndWait()
