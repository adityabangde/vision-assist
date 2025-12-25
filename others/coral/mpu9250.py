# mpu9250.py
import smbus
import time
import math

class MPU9250:
    def __init__(self, address=0x68):
        self.address = address
        self.bus = smbus.SMBus(1)
        
        # Wake up the MPU9250
        self.bus.write_byte_data(self.address, 0x6B, 0x00)
        time.sleep(0.1)

        self.bus.write_byte_data(self.address, 0x1C, 0x00)
        self.bus.write_byte_data(self.address, 0x1B, 0x00)
        
        # Initialize angles
        self.last_read_time = time.time()
        self.last_x_angle = 0.0
        self.last_y_angle = 0.0
        self.last_z_angle = 0.0
        self.gyro_offset_x = 0.0
        self.gyro_offset_y = 0.0
        self.gyro_offset_z = 0.0
        
        # Calibrate gyroscope
        print("Calibrating gyroscope...")
        self.calibrate_gyro()
        print("Calibration complete!")

    def read_raw_data(self, addr):
        high = self.bus.read_byte_data(self.address, addr)
        low = self.bus.read_byte_data(self.address, addr + 1)
        value = (high << 8) | low
        if value > 32767:
            value -= 65536
        return value

    def calibrate_gyro(self, num_readings=100):
        x_sum = 0
        y_sum = 0
        z_sum = 0
        
        for _ in range(num_readings):
            x = self.read_raw_data(0x43) * 0.007629394531250
            y = self.read_raw_data(0x45) * 0.007629394531250
            z = self.read_raw_data(0x47) * 0.007629394531250
            x_sum += x
            y_sum += y
            z_sum += z
            time.sleep(0.004)
        
        self.gyro_offset_x = x_sum / num_readings
        self.gyro_offset_y = y_sum / num_readings
        self.gyro_offset_z = z_sum / num_readings

    def get_angles(self):
        """Calculate pitch, roll, and yaw angles using complementary filter"""
        accel = self.get_accelerometer_data()
        gyro = self.get_gyroscope_data()
        
        current_time = time.time()
        dt = current_time - self.last_read_time
        self.last_read_time = current_time
        
        accel_x_angle = math.degrees(math.atan2(accel['y'], 
                       math.sqrt(accel['x']**2 + accel['z']**2)))
        accel_y_angle = math.degrees(math.atan2(-accel['x'], 
                       math.sqrt(accel['y']**2 + accel['z']**2)))
        
        self.last_x_angle = 0.98 * (self.last_x_angle + gyro['x'] * dt) + 0.02 * accel_x_angle
        self.last_y_angle = 0.98 * (self.last_y_angle + gyro['y'] * dt) + 0.02 * accel_y_angle
        self.last_z_angle += gyro['z'] * dt
        
        if self.last_z_angle > 180:
            self.last_z_angle -= 360
        elif self.last_z_angle < -180:
            self.last_z_angle += 360
        
        return {
            'pitch': round(self.last_x_angle, 1),
            'roll': round(self.last_y_angle, 1),
            'yaw': round(self.last_z_angle, 1)
        }

    def get_accelerometer_data(self):
        x = self.read_raw_data(0x3B) * 0.000061
        y = self.read_raw_data(0x3D) * 0.000061
        z = self.read_raw_data(0x3F) * 0.000061
        return {'x': x, 'y': y, 'z': z}

    def get_gyroscope_data(self):
        x = self.read_raw_data(0x43) * 0.007629394531250 - self.gyro_offset_x
        y = self.read_raw_data(0x45) * 0.007629394531250 - self.gyro_offset_y
        z = self.read_raw_data(0x47) * 0.007629394531250 - self.gyro_offset_z
        return {'x': x, 'y': y, 'z': z}
