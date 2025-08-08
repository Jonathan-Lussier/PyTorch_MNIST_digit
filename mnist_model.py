import torch
import torch.nn as nn

class MyNet(nn.Module):
    """A simple pytorch model for use with 28x28 image and 10 output features"""
    def __init__(self, *args, **kwargs) -> None:
        super(MyNet, self).__init__(*args, **kwargs)
        self.flatten = nn.Flatten(1,-1)
        self.fc_in = nn.Linear(784, 15)
        self.fc_hd = nn.Linear(15, 15)
        self.fc_out = nn.Linear(15, 10)
        self.activate = nn.Sigmoid()

    def forward(self, x):
        x = self.flatten(x)
        x = self.fc_in(x)
        x = self.activate(x)

        x = self.fc_hd(x)
        x = self.activate(x)

        x = self.fc_out(x)
        x = self.activate(x)
        return x

import numpy as np
from omegaconf import DictConfig, OmegaConf

def label_vec_to_output(inputs: np.ndarray) -> np.ndarray:
    # Create an identity matrix of size 10 and index into 
    return np.eye(10, dtype=np.int8)[inputs]

def create_batch(trn_cfg: DictConfig, image_file, label_file):
    """
    Given a hyper parameter cfg object, a loaded image file, and label file, 
    reads from both files and returns:

    input_batch: an ndarray of shape (batch_size, image_size_height, image_size_width) of type float32
    
    label_batch: an ndarray of shape (batch_size, possible_labels) of type int64
    """
    image_buffer = image_file.read(trn_cfg.image_size[0] * trn_cfg.image_size[1] * trn_cfg.batch_size)
    image_batch = np.frombuffer(image_buffer, dtype=np.uint8).astype(np.float32)
    image_batch = np.reshape(image_batch, shape = (trn_cfg.batch_size, 
                                                    trn_cfg.image_size[0], 
                                                    trn_cfg.image_size[1]))
    label_buffer = label_file.read(trn_cfg.batch_size)
    label_pre_batch = np.frombuffer(label_buffer, dtype=np.uint8).astype(np.int64)
    label_batch = label_pre_batch
    return(image_batch, label_batch)

import logging

def train(mdl: nn.Module, train_cfg):
    logging.basicConfig(level=logging.DEBUG)    
    optimizer = torch.optim.SGD(mdl.parameters(), lr= train_cfg.learning_rate, momentum=train_cfg.momentum)
    loss_fn = torch.nn.CrossEntropyLoss()
    num_batches = (train_cfg.dataset_size / train_cfg.batch_size)
    logging.info(f"number of batches per epoch: {num_batches}")


    for epochs in range(train_cfg.epochs):
        running_loss = 0.
        last_loss = 0.

        #per epoch code here
        logging.info(f"epoch {int(epochs)} out of {int(train_cfg.epochs)}")
        f = open(train_cfg.images_path, 'rb')
        f.read(16)
        l = open(train_cfg.labels_path,'rb')
        l.read(8)

        for batches in range(0, train_cfg.dataset_size, train_cfg.batch_size):
            images, labels = create_batch(train_cfg, f, l)
            images = torch.from_numpy(images)
            labels = torch.from_numpy(labels)
            optimizer.zero_grad()

            outputs = mdl(images)
            loss = loss_fn(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            #print(batches)
            if batches/train_cfg.batch_size == (num_batches-1):
                last_loss = running_loss / num_batches # loss per batch
                logging.info('  batch {} loss: {}'.format(batches + 1, last_loss))
                running_loss = 0.

if __name__ == "__main__": 
    train_cfg = OmegaConf.load("train.yaml")
    mymdl = MyNet()
    train(mymdl, train_cfg)
    torch.save(mymdl.state_dict(), "mdl_wghts.fckit")