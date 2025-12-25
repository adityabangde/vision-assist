import bluetooth
import time
import random

# Global socket variable
bt_socket = None

def bt_begin(device_name="ESP32"):
    """Connect to Bluetooth device - like WiFi.begin()"""
    global bt_socket
    
    nearby_devices = bluetooth.discover_devices(duration=8, lookup_names=True, flush_cache=True)
    
    for addr, name in nearby_devices:
        if device_name in name.upper():
            try:
                bt_socket = bluetooth.BluetoothSocket(bluetooth.RFCOMM)
                bt_socket.connect((addr, 1))
                print(f"Connected to {name}")
                return True
            except:
                bt_socket = None
                return False
    
    print("Device not found")
    return False

def bt_connected():
    """Check if connected - like WiFi.status()"""
    global bt_socket
    
    if bt_socket is None:
        return False
    
    try:
        bt_socket.getpeername()
        return True
    except:
        bt_socket = None
        return False

def bt_send(data):
    """Send data - like WiFi.print()"""
    global bt_socket
    
    if bt_socket is None:
        return False
    
    try:
        bt_socket.send(f"{data}\n".encode())
        return True
    except:
        bt_socket = None
        return False

def bt_disconnect():
    """Disconnect - like WiFi.disconnect()"""
    global bt_socket
    
    if bt_socket:
        bt_socket.close()
        bt_socket = None

# Usage - WiFi style
if bt_begin("ESP32"):
    count = 0
    try:
        while bt_connected():
            value = random.randint(0, 1000)
            if bt_send(value):
                print(f"Sent: {value}")
                count += 1
            else:
                print("Send failed")
                break
            time.sleep(0.01)
    except KeyboardInterrupt:
        print(f"Stopped at {count}")
    
    bt_disconnect()
else:
    print("Connection failed")
