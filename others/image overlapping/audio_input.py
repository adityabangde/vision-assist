import speech_recognition as sr
import os

LABEL_FILE = "coco_labels.txt"

def load_labels(file_path):
    if not os.path.exists(file_path):
        print(f"❌ File not found: {file_path}")
        return []
    with open(file_path, 'r') as f:
        return [line.strip().lower() for line in f if line.strip()]

def check_labels_in_sentence(sentence, labels):
    sentence = sentence.lower()
    return [label for label in labels if label in sentence]

def listen_and_match(labels):
    recognizer = sr.Recognizer()
    try:
        with sr.Microphone() as source:
            print("🎤 Listening via Bluetooth mic...")
            recognizer.adjust_for_ambient_noise(source)
            audio = recognizer.listen(source)

        print("🔍 Recognizing speech...")
        text = recognizer.recognize_google(audio)
        print(f"🗣 You said: {text}")

        matches = check_labels_in_sentence(text, labels)
        if matches:
            print("✅ Matched labels:", matches)
        else:
            print("❌ No labels matched.")

    except sr.UnknownValueError:
        print("⚠️ Could not understand audio.")
    except sr.RequestError as e:
        print(f"⚠️ API request error: {e}")
    except Exception as e:
        print(f"⚠️ Unexpected error: {e}")

if __name__ == "__main__":
    labels = load_labels(LABEL_FILE)
    if not labels:
        print("⚠️ No labels loaded. Exiting.")
    else:
        while True:
            listen_and_match(labels)
            again = input("\n🔁 Press Enter to listen again or type 'q' to quit: ")
            if again.strip().lower() == 'q':
                break
