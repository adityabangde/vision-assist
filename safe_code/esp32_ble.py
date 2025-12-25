import socket
import time
import subprocess
import bluetooth

# Fix for missing AF_BLUETOOTH constants
try:
    # Try to get the constants from the system
    import _socket
    socket.AF_BLUETOOTH = _socket.AF_BLUETOOTH
    socket.BTPROTO_RFCOMM = _socket.BTPROTO_RFCOMM
except:
    # Fallback values for Raspberry Pi
    socket.AF_BLUETOOTH = 31
    socket.BTPROTO_RFCOMM = 3

# Alternative approach - use bluetooth module's socket
def create_bluetooth_socket():
    try:
        return bluetooth.BluetoothSocket(bluetooth.RFCOMM)
    except:
        return socket.socket(socket.AF_BLUETOOTH, socket.SOCK_STREAM, socket.BTPROTO_RFCOMM)

class ESP32Bluetooth:
    def __init__(self, device_name="ESP32_Device"):
        self.device_name = device_name
        self.mac_address = None
        self.sock = None
        self.connected = False
        self.channel = 1
    
    def find_service_channel(self):
        """Find the correct RFCOMM channel"""
        try:
            services = bluetooth.find_service(address=self.mac_address)
            for service in services:
                if 'Serial' in service['name'] or 'SPP' in service['name']:
                    self.channel = service['port']
                    print(f"Found service on channel {self.channel}")
                    return True
            # If no specific service found, try channels 1-30
            for ch in range(1, 31):
                try:
                    test_sock = create_bluetooth_socket()
                    test_sock.settimeout(2)
                    test_sock.connect((self.mac_address, ch))
                    test_sock.close()
                    self.channel = ch
                    print(f"Found working channel: {ch}")
                    return True
                except:
                    continue
            return False
        except:
            return False
    
    def scan_for_device(self):
        """Scan for the device"""
        try:
            print(f"Scanning for {self.device_name}...")
            nearby_devices = bluetooth.discover_devices(duration=8, lookup_names=True)
            
            for addr, name in nearby_devices:
                if self.device_name in name:
                    self.mac_address = addr
                    print(f"Found {name}: {addr}")
                    return True
            
            print(f"Device {self.device_name} not found")
            return False
        except Exception as e:
            print(f"Scan error: {e}")
            return False
    
    def connect(self):
        """Connect to ESP32"""
        if not self.mac_address:
            if not self.scan_for_device():
                return False
        
        if not self.find_service_channel():
            print("No usable service found, trying default channel 1")
            self.channel = 1
        
        try:
            self.sock = create_bluetooth_socket()
            self.sock.connect((self.mac_address, self.channel))
            self.connected = True
            print(f"Connected on channel {self.channel}")
            return True
        except Exception as e:
            print(f"Connection failed: {e}")
            return False
    
    def send(self, data):
        if not self.connected:
            return False
        try:
            self.sock.send(f"{data}\n".encode())
            return True
        except:
            self.connected = False
            return False
    
    def receive(self):
        if not self.connected:
            return None
        try:
            self.sock.settimeout(1.0)
            data = self.sock.recv(1024).decode().strip()
            return data
        except:
            return None
    
    def close(self):
        self.connected = False
        if self.sock:
            self.sock.close()

### Usage
##esp32 = ESP32Bluetooth("ESP32_Robot")
##
##if esp32.connect():
##    try:
##        while True:
##            esp32.send("SERVO:90")
##            data = esp32.receive()
##            if data:
##                print(f"Received: {data}")
##            time.sleep(1)
##    except KeyboardInterrupt:
##        esp32.close()

