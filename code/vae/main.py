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
config_path = '/home/kelton/deep_learning/code/vae/configs/config.yaml'
with open(config_path, 'r') as file:
    config = yaml.safe_load(file)
#-------------------- Setup PyTorch -------------------------------------------------------------------------------------
# select hardware to run on
device = torch.accelerator.current_accelerator().type if torch.accelerator.is_available() else "cpu"
print(f"\tusing {device} device")
#-------------------- Generate Bimodal Sin Data -------------------------------------------------------------------------
# extract sin data parameters
n               = config['bimodal_sin']['n']
x_range         = config['bimodal_sin']['x_range']
mag             = config['bimodal_sin']['mag']
period          = config['bimodal_sin']['period']
noise_std       = config['bimodal_sin']['noise_std']
batch_size      = config['bimodal_sin']['batch_size']
# generate training data loader
sin_train_dl = sin_data.generate(
    n, x_range, mag, noise_std, period, batch_size
)
#-------------------- Generate 3DOF Robot Data --------------------------------------------------------------------------
# extract sin data parameters
n               = config['robot_data']['n']
L               = config['robot_data']['L']
noise_std       = config['robot_data']['noise_std']
batch_size      = config['robot_data']['batch_size']
# generate training data loader
robot_train_dl, forward_kinematics = robot_data.generate(
    n, L, noise_std, batch_size
)

'''
#########################################################################################################################
# SIN CVAE
#########################################################################################################################
print('\n-------------------- CVAE --------------------------------------------------------------------------------------')
# extract dimension parametres from config
z_dim = config['sin_dimensions']['z_dim']
condition_dim = config['sin_dimensions']['condition_dim']
gen_output_dim = config['sin_dimensions']['gen_output_dim']
# extract prior model params
nn_type             = 'prior'
model_type          = 'pnn'
model_path          = config['sin_models'][nn_type]['model_path']
input_dim           = condition_dim
output_dim          = z_dim
hidden_dim          = config['sin_models'][nn_type]['hidden_dim']
prior_params        = [model_path, model_type, input_dim, output_dim, hidden_dim]
# extract encoder model params
nn_type             = 'encoder'
model_type          = 'pnn'
model_path          = config['sin_models'][nn_type]['model_path']
input_dim           = condition_dim + gen_output_dim
output_dim          = z_dim
hidden_dim          = config['sin_models'][nn_type]['hidden_dim']
encoder_params      = [model_path, model_type, input_dim, output_dim, hidden_dim]
# extract decoder model params
nn_type             = 'decoder'
model_type          = 'pnn'
model_path          = config['sin_models'][nn_type]['model_path']
input_dim           = condition_dim + z_dim
output_dim          = gen_output_dim
hidden_dim          = config['sin_models'][nn_type]['hidden_dim']
decoder_params      = [model_path, model_type, input_dim, output_dim, hidden_dim]
# extract training parameters
loss_fcn            = loss.cvae
epochs              = config['sin_models']['train']['epochs']
learn_rate          = config['sin_models']['train']['learn_rate']
beta_final          = config['sin_models']['train']['beta_final']
warmup_epochs       = config['sin_models']['train']['warmup_epochs']
loss_path           = config['sin_models']['train']['loss_path']
training_params     = [loss_fcn, sin_train_dl, epochs, learn_rate, beta_final, warmup_epochs, loss_path]
# load/train deterministic model
model_params        = [prior_params, encoder_params, decoder_params]
models, loss_data = load_model(model_params, training_params)
# validate model
validate.sin_cvae(models, x_range, mag, period, loss_data)
'''

#########################################################################################################################
# ROBOT CVAE
#########################################################################################################################
print('\n-------------------- CVAE --------------------------------------------------------------------------------------')
# extract dimension parametres from config
z_dim = config['robot_dimensions']['z_dim']
condition_dim = config['robot_dimensions']['condition_dim']
gen_output_dim = config['robot_dimensions']['gen_output_dim']
# extract prior model params
nn_type             = 'prior'
model_type          = 'pnn'
model_path          = config['robot_models'][nn_type]['model_path']
input_dim           = condition_dim
output_dim          = z_dim
hidden_dim          = config['robot_models'][nn_type]['hidden_dim']
prior_params        = [model_path, model_type, input_dim, output_dim, hidden_dim]
# extract encoder model params
nn_type             = 'encoder'
model_type          = 'pnn'
model_path          = config['robot_models'][nn_type]['model_path']
input_dim           = condition_dim + gen_output_dim
output_dim          = z_dim
hidden_dim          = config['robot_models'][nn_type]['hidden_dim']
encoder_params      = [model_path, model_type, input_dim, output_dim, hidden_dim]
# extract decoder model params
nn_type             = 'decoder'
model_type          = 'pnn'
model_path          = config['robot_models'][nn_type]['model_path']
input_dim           = condition_dim + z_dim
output_dim          = gen_output_dim
hidden_dim          = config['robot_models'][nn_type]['hidden_dim']
decoder_params      = [model_path, model_type, input_dim, output_dim, hidden_dim]
# extract training parameters
loss_fcn            = loss.cvae
epochs              = config['robot_models']['train']['epochs']
learn_rate          = config['robot_models']['train']['learn_rate']
beta_final          = config['robot_models']['train']['beta_final']
warmup_epochs       = config['robot_models']['train']['warmup_epochs']
loss_path           = config['robot_models']['train']['loss_path']
training_params     = [loss_fcn, robot_train_dl, epochs, learn_rate, beta_final, warmup_epochs, loss_path]
# load/train deterministic model
model_params        = [prior_params, encoder_params, decoder_params]
models, loss_data = load_model(model_params, training_params)
# validate model
validate.robot_cvae(models, L, forward_kinematics, loss_data)

plt.show()