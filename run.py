import mnist_model
import torch
import matplotlib.pyplot as plt
import numpy as np
from omegaconf import OmegaConf, DictConfig
train_cfg = OmegaConf.load("train.yaml")

mymdl = mnist_model.MyNet()
mymdl.load_state_dict(torch.load("mdl_wghts.fckit", weights_only=True))
mymdl.eval()

f = open(train_cfg.test_images_path, 'rb')
f.read(16)
l = open(train_cfg.test_labels_path,'rb')
l.read(8)



image_buffer = f.read(train_cfg.image_size[0] * train_cfg.image_size[1] * train_cfg.batch_size)
image_batch = np.frombuffer(image_buffer, dtype=np.uint8).astype(np.float32)
image_batch = np.reshape(image_batch, shape = (train_cfg.batch_size, 
                                                train_cfg.image_size[0], 
                                                train_cfg.image_size[1]))
label_buffer = l.read(train_cfg.batch_size)
label_pre_batch = np.frombuffer(label_buffer, dtype=np.uint8).astype(np.int64)
label_batch = mnist_model.label_vec_to_output(label_pre_batch)

choice = 6
image = np.asarray(image_batch[choice]).squeeze()
plt.imshow(image)
plt.show()
print("image key: ", label_pre_batch[choice])

inlayer = torch.from_numpy(image)
mdl_guess = mymdl(inlayer.unsqueeze_(0))
torch.set_printoptions(precision=4, sci_mode=False)
print("network's output: ", mdl_guess)
guess = torch.argmax(mdl_guess.squeeze_(0)).item()
print("network's guess: ", guess)