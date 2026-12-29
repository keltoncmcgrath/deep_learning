import yaml
import torch
import numpy as np
import matplotlib.pyplot as plt
from models.get_model import load_model
from data import sin_data, robot_data
from losses import loss
from validation import validate 


#########################################################################################################################
# SETUP SCRIPT AND GENERATE SYNTHETIC DATA
#########################################################################################################################
#-------------------- Import Config File --------------------------------------------------------------------------------
config_path = '/home/kelton/deep_learning/code/mdn/configs/config.yaml'
with open(config_path, 'r') as file:
    config = yaml.safe_load(file)
#-------------------- Setup PyTorch -------------------------------------------------------------------------------------
# select hardware to run on
    device = torch.accelerator.current_accelerator().type if torch.accelerator.is_available() else "cpu"
print(f"\tusing {device} device")
#-------------------- Generate Synthetic Sine Data ----------------------------------------------------------------------
# define sin data parameters
n           = config['sin_data']['n']                     # number of data points
batch_size  = config['sin_data']['batch_size']   # batch size
period      = config['sin_data']['period']           # period of sin wave
noise_std   = config['sin_data']['noise_std']     # standard deviation of data noise
seed        = config['sin_data']['seed']               # rng seed
# generate data and return pytorch data loaders
sin_training_loader, sin_validation_loader, x_data, y_data = sin_data.generate(n, batch_size, period, noise_std, seed=seed)
# sort synthetic data
idx         = np.argsort(y_data)
x_data      = x_data[idx]
y_data      = y_data[idx]
#-------------------- Generate Synthetic 2DOF Robot Arm Data -------------------------------------------------------------
# define robot data parameters
L1              = config['robot_data']['L1']
L2              = config['robot_data']['L2']
robot_params    = (L1, L2)
n               = config['robot_data']['n']
batch_size      = config['robot_data']['batch_size']
noise_std       = config['robot_data']['noise_std']
seed            = config['robot_data']['seed']
# generate data
robot_training_loader, robot_validation_loader, robot_x_data, robot_y_data = robot_data.generate(n, batch_size, robot_params, noise_std, seed)

'''
#########################################################################################################################
# DETERMINISTIC NETWORK WITH SIN DATA (SISO)
#########################################################################################################################
print('\n-------------------- DETERMINISTIC NETWORK ---------------------------------------------------------------------')
# extract model parameters
model_type          = 'deterministic'
model_path          = config[model_type]['model']['model_path']
input_dim           = config[model_type]['model']['input_dim']       # input dimension (x)
output_dim          = config[model_type]['model']['output_dim']     # output dimension (y)
hidden_dim          = config[model_type]['model']['hidden_dim']     # number of nodes in hidden layers
model_params        = [model_path, model_type, input_dim, output_dim, hidden_dim]
# extract training parameters
loss_fcn            = loss.deterministic
epochs              = config[model_type]['train']['epochs']
learn_rate          = float(config[model_type]['train']['learn_rate'])
training_params     = [loss_fcn, sin_training_loader, epochs, learn_rate]
# load/train deterministic model
model, loss_data    = load_model(model_params, training_params)
# validate model
validate.deterministic(model, sin_validation_loader, x_data, y_data, loss_data)


#########################################################################################################################
# MIXTURE DENSITY NETWORKS WITH SIN DATA (SIS0)
#########################################################################################################################
for g in [1, 2, 3, 4]:
    print(f'-------------------- {g} COMPONENT SISO MDN ----------------------------------------------------------------------')
    # extract model parameters
    model_type          = 'mdn'
    model_path          = config[model_type+f'_siso_{g}']['model']['model_path']
    input_dim           = config[model_type+f'_siso_{g}']['model']['input_dim']
    output_dim          = config[model_type+f'_siso_{g}']['model']['output_dim']
    hidden_dim          = config[model_type+f'_siso_{g}']['model']['hidden_dim']
    low_rank_dim        = config[model_type+f'_siso_{g}']['model']['low_rank_dim']
    num_gauss           = config[model_type+f'_siso_{g}']['model']['num_gauss']
    model_params        = [model_path, model_type, input_dim, output_dim, hidden_dim, low_rank_dim, num_gauss]
    # extract training parameters
    loss_fcn            = loss.mdn
    epochs              = config[model_type+f'_siso_{g}']['train']['epochs']
    learn_rate          = float(config[model_type+f'_siso_{g}']['train']['learn_rate'])
    training_params     = [loss_fcn, sin_training_loader, epochs, learn_rate]
    # load/train deterministic model
    model, loss_data    = load_model(model_params, training_params)
    # validate model
    validate.mdn_siso(model, sin_validation_loader, x_data, y_data, loss_data)

'''
#########################################################################################################################
# MIXTURE DENSITY NETWORKS WITH ROBOT DATA (MIMO)
#########################################################################################################################
print(f'-------------------- MIMO MDN ---------------------------------------------------------------------------------')
# extract model parameters
model_type          = 'mdn'
model_path          = config[model_type+'_mimo']['model']['model_path']
input_dim           = config[model_type+'_mimo']['model']['input_dim']
output_dim          = config[model_type+'_mimo']['model']['output_dim']
hidden_dim          = config[model_type+'_mimo']['model']['hidden_dim']
low_rank_dim        = config[model_type+'_mimo']['model']['low_rank_dim']
num_gauss           = config[model_type+'_mimo']['model']['num_gauss']
model_params        = [model_path, model_type, input_dim, output_dim, hidden_dim, low_rank_dim, num_gauss]
# extract training parameters
loss_fcn            = loss.mdn
epochs              = config[model_type+'_mimo']['train']['epochs']
learn_rate          = float(config[model_type+'_mimo']['train']['learn_rate'])
training_params     = [loss_fcn, robot_training_loader, epochs, learn_rate]
# load/train deterministic model
model, loss_data    = load_model(model_params, training_params)
# validate model
validate.mdn_mimo(model, robot_params, loss_data)
plt.show()