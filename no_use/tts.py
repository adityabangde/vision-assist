import subprocess

while True:
    text = input("Enter text: ")
    if text.lower() == 'quit':
        break
    subprocess.run(['espeak-ng', text])
