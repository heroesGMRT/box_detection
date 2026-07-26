import sys
if sys.prefix == '/usr':
    sys.real_prefix = sys.prefix
    sys.prefix = sys.exec_prefix = '/home/heroes/Workspace/Box_Detection_ws/install/red_box_detector'
