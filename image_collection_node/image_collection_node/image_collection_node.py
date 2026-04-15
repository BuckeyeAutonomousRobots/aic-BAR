import csv
import h5py
from cv_bridge import CvBridge
import numpy as np

import rclpy
from rclpy.node import Node
from std_msgs.msg import Float64, Int32
from sensor_msgs.msg import Image

from message_filters import ApproximateTimeSynchronizer

from aic_model_interfaces.msg import Observation
from aic_task_interfaces.msg import Task
from tf2_ros import TransformException
from tf2_ros.buffer import Buffer
from tf2_ros.transform_listener import TransformListener

class DataCollectionNode(Node):
    def __init__(self):
        super().__init__('data_collection_node')
        self.get_logger().info('Data Collection Node has been started.')

        # TODO: Add datasets for each camera
        f = h5py.File("images.hdf5", "a")
        center_set = f.create_dataset("center", (), maxshape=(None, None))
        bridge = CvBridge()
        
        self.tf2_file = open("tf2.csv", "w", newline="")
        self.writer = csv.writer(self.tf2_file)
        self.writer.writerow(["timestamp", "posX", "posY", "posZ"])

        # Declare parameters for TF2 frames
        self.target_frame = self.declare_parameter(
            'target_frame', 'r1/base').get_parameter_value().string_value
        self.source_frame = self.declare_parameter(
            'source_frame', 'r1/tcp_0').get_parameter_value().string_value
        
        self.center_camera_sub = self.create_subscription(
            Image,
            '/center_camera/image',
            10
        )
        self.left_camera_sub = self.create_subscription(
            Image,
            '/left_camera/image',
            10
        )
        self.right_camera_sub = self.create_subscription(
            Image,
            '/right_camera/image',
            10
        )

        queue_size = 10
        max_delay = 0.1
        self.time_sync = ApproximateTimeSynchronizer(
            [self.center_camera_sub, self.left_camera_sub, self.right_camera_sub],
            queue_size,
            max_delay,
            allow_headerless=True)
        
        self.time_sync.registerCallback(self.synchronized_callback)

    def synchronized_callback(self, center_msg, left_msg, right_msg):
        # This callback is called only when all three messages are available within the time window
        timestamp = self.get_clock().now().to_msg().sec + self.get_clock().now().to_msg().nanosec * 1e-9

        tf_x, tf_y, tf_z = None, None, None
        try:
            t = self.tf_buffer.lookup_transform(
                self.target_frame,
                self.source_frame,
                rclpy.time.Time())
            
            # Extract translation (x, y, z position)
            # TODO: Collect rotation data
            tf_x = t.transform.translation.x
            tf_y = t.transform.translation.y
            tf_z = t.transform.translation.z
            
        except TransformException as ex:
            self.get_logger().warn(
                f'Could not transform {self.source_frame} to {self.target_frame}: {ex}')
            # Continue with None values if transform fails
        
        self.get_logger().info(
            f'[{timestamp:.3f}] Synchronized - Center: {center_msg.data}, '
            f'Left: {left_msg.data}, Right: {right_msg.data})'
            f'TF: ({tf_x}, {tf_y}, {tf_z})'
        )

        cv_image = bridge.imgmsg_to_cv2(center_msg, desired_encoding='passthrough')
        # TODO: Add images to their datasets

        self.writer.writerow([
            timestamp,
            tf_x,
            tf_y,
            tf_z
        ])
        self.tf2_file.flush()

    def __del__(self):
        if hasattr(self, 'image_file'):
            self.image_file.close()
            self.get_logger().info('Image file closed')
        if hasattr(self, 'tf2_file'):
            self.tf2_file.close()
            self.get_logger().info('TF2 file closed')


def main(args=None):
    rclpy.init(args=args)
    data_collection_node = DataCollectionNode()
    
    try:
        rclpy.spin(data_collection_node)
    except KeyboardInterrupt:
        pass
    finally:
        # Close CSV file explicitly before destroying node
        if hasattr(data_collection_node, 'tf2_file') and not data_collection_node.tf2_file.closed:
            data_collection_node.tf2_file.close()
            print(f"TF2 file saved successfully")
    
        data_collection_node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()