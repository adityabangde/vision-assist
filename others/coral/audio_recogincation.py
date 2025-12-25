import speech_recognition as sr
import pyaudio


def listen_for_commands(device_index=None):
    # Initialize recognizer
    recognizer = sr.Recognizer()
    
    # Dictionary of keywords to detect
    navigation_keywords = {
        'exit': ['exit', 'exit door', 'door'],
        'furniture': ['chair', 'table', 'bench'],
        'path': ['sidewalk', 'pathway', 'side walk']
    }
    
    try:
        with sr.Microphone(device_index=device_index) as source:
            print("\nListening for commands...")
            
            # Reduce ambient noise
            print("Adjusting for ambient noise...")
            recognizer.adjust_for_ambient_noise(source, duration=1)
            
            while True:
                try:
                    # Listen for input
                    audio = recognizer.listen(source, timeout=5, phrase_time_limit=3)
                    
                    # Convert speech to text
                    command = recognizer.recognize_google(audio).lower()
                    print(f"Heard: {command}")
                    
                    # Check for keywords in the command
                    for category, keywords in navigation_keywords.items():
                        if any(keyword in command for keyword in keywords):
                            detected_keywords = [k for k in keywords if k in command]
                            print(f"Detected {category}: {', '.join(detected_keywords)}")
                            
                except sr.WaitTimeoutError:
                    continue
                except sr.UnknownValueError:
                    print("Could not understand audio")
                except sr.RequestError:
                    print("Could not request results")
                    
    except KeyboardInterrupt:
        print("\nStopping voice detection...")
    except Exception as e:
        print(f"Error: {str(e)}")

if __name__ == "__main__":
    # You can specify the device_index for your Bluetooth headset
    # If not specified, it will use the default input device
    listen_for_commands()
