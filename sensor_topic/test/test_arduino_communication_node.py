from sensor_topic.arduino_communication_node import (
    ArduinoCommunicationNode,
    parse_rotation_line,
)


class FakeSerial:
    def __init__(self):
        self.data = bytearray()
        self.events = []

    @property
    def in_waiting(self):
        return len(self.data)

    def feed(self, data):
        self.data.extend(data)

    def read(self, size):
        self.events.append('read')
        result = bytes(self.data[:size])
        del self.data[:size]
        return result

    def write(self, data):
        self.events.append(('write', data))
        return len(data)

    def flush(self):
        self.events.append('flush')


class FakeScalarPublisher:
    def __init__(self):
        self.messages = []

    def publish(self, message):
        self.messages.append(message.data)


def test_parse_complete_rotation_frame():
    assert parse_rotation_line('R,560,2.74,55') == 560
    assert parse_rotation_line('R,420,2.05,41') == 420


def test_reject_malformed_rotation_frame():
    assert parse_rotation_line('R,1024,5.00,100') is None
    assert parse_rotation_line('R,bad,2.50,50') is None
    assert parse_rotation_line('R,490,2.40') is None


def test_rotation_frame_is_published_separately():
    node = object.__new__(ArduinoCommunicationNode)
    node.serial = FakeSerial()
    node.rx_buffer = bytearray()
    node.debug_serial_lines = False
    node.steering_raw_publisher = FakeScalarPublisher()

    node.serial.feed(b'R,490,2.39,48\n')
    node.read_available()

    assert node.steering_raw_publisher.messages == [490]


def test_fragmented_and_bad_rotation_frames_do_not_close_serial():
    node = object.__new__(ArduinoCommunicationNode)
    node.serial = FakeSerial()
    node.rx_buffer = bytearray()
    node.debug_serial_lines = False
    node.steering_raw_publisher = FakeScalarPublisher()

    node.serial.feed(b'R,490,2.')
    node.read_available()
    assert node.steering_raw_publisher.messages == []

    node.serial.feed(b'39,48\nR,broken\n')
    node.read_available()
    assert node.steering_raw_publisher.messages == [490]
    assert node.serial is not None


def test_poll_writes_motor_command_before_reading_feedback():
    node = object.__new__(ArduinoCommunicationNode)
    node.serial = FakeSerial()
    node.serial.feed(b'R,490,2.39,48\n')
    node.rx_buffer = bytearray()
    node.debug_serial_lines = False
    node.steering_raw_publisher = FakeScalarPublisher()
    node.command = (15, -20)
    node.last_command_received = __import__('time').monotonic()
    node.command_timeout_sec = 0.5

    node.poll()

    assert node.serial.events[0] == ('write', b'15 -20\n')
    assert node.serial.events[2] == 'read'
    assert node.steering_raw_publisher.messages == [490]


def test_bridge_watchdog_sends_stop_for_stale_command():
    node = object.__new__(ArduinoCommunicationNode)
    node.serial = FakeSerial()
    node.rx_buffer = bytearray()
    node.command = (150, 130)
    node.last_command_received = 0.0
    node.command_timeout_sec = 0.5

    node.poll()

    assert node.serial.events[0] == ('write', b'0 0\n')
