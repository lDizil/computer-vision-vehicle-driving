import json, os, platform, sys
from pathlib import Path
import cv2, torch, torchvision, transformers
from torch.nn.functional import grid_sample
assert not torch.cuda.is_available()
torch.set_num_threads(4)
a=torch.tensor([[1.,2.],[3.,4.]])
assert torch.equal(a @ a, torch.tensor([[7.,10.],[15.,22.]]))
y=torch.arange(16.).reshape(1,1,4,4)
assert torch.nn.functional.conv2d(y,torch.ones(1,1,2,2))[0,0,0,0]==10.
assert grid_sample(y,torch.zeros(1,1,1,2),align_corners=True)[0,0,0,0]==7.5
assert torchvision.ops.nms(torch.tensor([[0.,0.,1.,1.],[0.,0.,1.,1.]]), torch.tensor([.9,.2]),.5).tolist()==[0]
assert os.geteuid()==65534 and sorted(x.name for x in Path('/sys/class/net').iterdir())==['lo']
assert not Path('/run/containerd/containerd.sock').exists() and not Path('/study').exists()
print(json.dumps({'system':platform.system(),'machine':platform.machine(),'python':platform.python_version(),
                  'torch':torch.__version__,'torchvision':torchvision.__version__,'torch_cpu_capability':torch.backends.cpu.get_cpu_capability(),
                  'opencv':cv2.__version__,'transformers':transformers.__version__,'uid':os.geteuid(),
                  'read_only_model_container':True,'visible_interfaces':['lo'],'tensor_kernels':['matmul','conv2d','grid_sample','nms']}))
