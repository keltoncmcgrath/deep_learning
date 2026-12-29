import yaml
import torch
import matplotlib.pyplot as plt
from pathlib import Path
from data import multi_gauss, inverse_kinematics
from models.load_model import load_model
from losses import loss
from validation import validate


#########################################################################################################################
# SETUP SCRIPT AND GENERATE SYNTHETIC DATA
#########################################################################################################################
#-------------------- Import Config File --------------------------------------------------------------------------------
config_path = Path(__file__).resolve().parent / 'configs' / 'config.yaml'
with open(config_path, 'r') as file:
    config = yaml.safe_load(file)
#-------------------- Setup PyTorch -------------------------------------------------------------------------------------
# select hardware to run on
device = torch.accelerator.current_accelerator().type if torch.accelerator.is_available() else 'cpu'
print(f'\tusing {device} device')
#-------------------- Generate Gaussian Mixture Data --------------------------------------------------------------------
# extract Gaussian mixture parameters
n               = config['multi_gauss']['n']
num_components  = config['multi_gauss']['num_components']
variance        = config['multi_gauss']['variance']
radius          = config['multi_gauss']['radius']
batch_size      = config['multi_gauss']['batch_size']
seed            = config['multi_gauss']['seed']
# generate training data loader
multi_gauss_train_dl = multi_gauss.generate_conditional(
    n, num_components, variance, radius, batch_size, seed
)
#-------------------- Generate Inverse Kinematics Data ------------------------------------------------------------------
# extract robot data parameters
robot_n          = config['inverse_kinematics']['n']
L                = config['inverse_kinematics']['L']
noise_std        = config['inverse_kinematics']['noise_std']
robot_batch_size = config['inverse_kinematics']['batch_size']
robot_seed       = config['inverse_kinematics']['seed']
# generate training data loader
robot_train_dl = inverse_kinematics.generate(
    robot_n, L, noise_std, robot_batch_size, robot_seed
)
'''
#########################################################################################################################
# CONDITIONAL FLOW MATCHING WITH GAUSSIAN MIXTURE DATA
#########################################################################################################################
print('\n-------------------- CONDITIONAL FLOW MATCHING ------------------------------------------------------------------')
# extract model parameters
model_config        = config['flow_matching']['model']
model_path          = Path(__file__).resolve().parent / model_config['model_path']
model_params        = {key: model_config[key] for key in ('input_dim', 'output_dim', 'hidden_dim', 'num_hidden_layers')}
# check that model dimensions match the Gaussian mixture data and conditions
if model_params['input_dim'] != 3 + num_components or model_params['output_dim'] != 2:
    raise ValueError('Model dimensions must match the 2D points, time, and component conditions')
# extract training parameters
loss_fcn            = loss.flow_matching
epochs              = config['flow_matching']['train']['epochs']
learn_rate          = float(config['flow_matching']['train']['learn_rate'])
training_params     = [loss_fcn, multi_gauss_train_dl, epochs, learn_rate]
# load or train model
model, loss_data = load_model(model_path, model_params, config['multi_gauss'], training_params, device)
# extract validation parameters
num_samples         = config['flow_matching']['validation']['num_samples']
num_steps           = config['flow_matching']['validation']['num_steps']
validation_seed     = config['flow_matching']['validation']['seed']
# validate model and display plots
validate.multi_gauss(model, multi_gauss_train_dl, num_components, num_samples, num_steps, validation_seed, loss_data)
'''
#########################################################################################################################
# CONDITIONAL FLOW MATCHING WITH INVERSE KINEMATICS DATA
#########################################################################################################################
print('\n-------------------- ROBOT CONDITIONAL FLOW MATCHING ------------------------------------------------------------')
# extract model parameters
robot_model_config  = config['robot_flow_matching']['model']
robot_model_path    = Path(__file__).resolve().parent / robot_model_config['model_path']
robot_model_params  = {key: robot_model_config[key] for key in ('input_dim', 'output_dim', 'hidden_dim', 'num_hidden_layers')}
# check dimensions for six joint values, time, and two position coordinates
if robot_model_params['input_dim'] != 9 or robot_model_params['output_dim'] != 6:
    raise ValueError('Robot model dimensions must match the joint values, time, and position conditions')
# extract training parameters
robot_epochs        = config['robot_flow_matching']['train']['epochs']
robot_learn_rate    = float(config['robot_flow_matching']['train']['learn_rate'])
robot_training_params = [loss.flow_matching, robot_train_dl, robot_epochs, robot_learn_rate]
# load or train robot model
robot_model, robot_loss_data = load_model(
    robot_model_path, robot_model_params, config['inverse_kinematics'], robot_training_params, device
)
# extract robot validation parameters
robot_validation    = config['robot_flow_matching']['validation']
target              = robot_validation['target']
robot_num_samples   = robot_validation['num_samples']
robot_num_steps     = robot_validation['num_steps']
robot_validation_seed = robot_validation['seed']
# validate robot model and display plots
validate.inverse_kinematics(robot_model, L, target, robot_num_samples, robot_num_steps, robot_validation_seed, robot_loss_data)
plt.show()
