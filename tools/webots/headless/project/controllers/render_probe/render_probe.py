from controller import Supervisor
from hashlib import sha256
import json
from os import environ
from pathlib import Path
import platform

robot = Supervisor()
camera = robot.getDevice('camera')
camera.enable(50)
position = robot.getFromDef('TARGET').getField('translation')
observations = []
for i in range(5):
    position.setSFVec3f([3., 0.5 - i * .30, .6])
    if robot.step(50) == -1:
        break
    data = camera.getImage()
    if data is None or len(data) != 4 * 256 * 144:
        break
    colors = {tuple(data[j:j+3]) for j in range(0, len(data), 28)}
    observations.append({'time_s': robot.getTime(), 'image_bytes':len(data), 'rgb_colors_sampled':len(colors),
                         'sha256':sha256(data).hexdigest()})

valid = (len(observations) == 5 and all(o['rgb_colors_sampled'] >= 2 for o in observations)
         and len({o['sha256'] for o in observations}) >= 3)
Path(environ['MV_HEADLESS_RECEIPT']).write_text(json.dumps({
    'engine': 'Webots R2027a', 'scope': 'model-free camera probe', 'display': environ['DISPLAY'],
    'machine': platform.machine(), 'frames': observations, 'passed': valid}, indent=2)+'\n')
robot.simulationQuit(0 if valid else 1)
robot.step(50)
