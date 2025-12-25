# mpu9250_yaw.py
import smbus
import time

class MPU9250:
    def __init__(self, address=0x68):
        self.bus = smbus.SMBus(1)
        self.bus.write_byte_data(address, 0x6B, 0x00)
        time.sleep(0.1)
        self.bus.write_byte_data(address, 0x1B, 0x00)
        
        self.last_time = time.time()
        self.yaw = 0.0
        self.gyro_z_offset = 0.0
        
        print("Calibrating...")
        z_sum = 0
        for _ in range(200):
            high = self.bus.read_byte_data(address, 0x47)
            low = self.bus.read_byte_data(address, 0x48)
            raw = (high << 8) | low
            if raw > 32767: raw -= 65536
            z_sum += raw * 0.007629394531250
            time.sleep(0.002)
        
        self.gyro_z_offset = z_sum / 200
        print("Ready!")

    def get_yaw(self):
        high = self.bus.read_byte_data(0x68, 0x47)
        low = self.bus.read_byte_data(0x68, 0x48)
        raw = (high << 8) | low
        if raw > 32767: raw -= 65536
        
        gyro_z = raw * 0.007629394531250 - self.gyro_z_offset
        current_time = time.time()
        dt = current_time - self.last_time
        self.last_time = current_time
        
        self.yaw += gyro_z * dt
        if self.yaw > 180: self.yaw -= 360
        elif self.yaw < -180: self.yaw += 360
        
        return round(self.yaw / 5) * 5  # Round to nearest 5 degrees

    def reset_yaw(self):
        """Reset yaw to 0 without recalibrating - instant, non-blocking"""
        self.yaw = 0.0
        self.last_time = time.time()  # Reset time reference to avoid dt issues
        
    def recalibrate(self):
        """Full recalibration - blocking, use only when stationary"""
        print("Recalibrating...")
        z_sum = 0
        for _ in range(200):
            high = self.bus.read_byte_data(0x68, 0x47)
            low = self.bus.read_byte_data(0x68, 0x48)
            raw = (high << 8) | low
            if raw > 32767: raw -= 65536
            z_sum += raw * 0.007629394531250
            time.sleep(0.002)
        
        self.gyro_z_offset = z_sum / 200
        self.yaw = 0.0  # Reset yaw to 0
        print("Recalibration complete!")

### Usage
##if __name__ == "__main__":
##    mpu = MPU9250()
##    
##    try:
##        while True:
##            yaw = mpu.get_yaw()
##            print(f"Yaw: {yaw}°")
##            time.sleep(0.05)  # 20Hz for better precision
##    except KeyboardInterrupt:
##        print("\nStopped")
