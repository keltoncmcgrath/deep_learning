import yaml
import torch
import matplotlib.pyplot as plt
from models.get_model import load_model
from data import sin_data, ackermann_data
from losses import loss
from validation import validate 


#########################################################################################################################
# SETUP SCRIPT AND GENERATE SYNTHETIC DATA
#########################################################################################################################
#-------------------- Import Config File --------------------------------------------------------------------------------
config_path = '/home/kelton/deep_learning/code/ensembles/configs/config.yaml'
with open(config_path, 'r') as file:
    config = yaml.safe_load(file)
#-------------------- Setup PyTorch -------------------------------------------------------------------------------------
# select hardware to run on
    device = torch.accelerator.current_accelerator().type if torch.accelerator.is_available() else "cpu"
print(f"\tusing {device} device")
#-------------------- Generate Synthetic Data ---------------------------------------------------------------------------
# extract sin data parameters
n_train         = config['sin_data']['train']['n_train']
x_range         = config['sin_data']['train']['x_range']
gap             = config['sin_data']['train']['gap']
gap_frac        = config['sin_data']['train']['gap_frac']
batch_size      = config['sin_data']['train']['batch_size']
seed            = config['sin_data']['train']['seed']
n_test          = config['sin_data']['test']['n_test']
x_test_range    = config['sin_data']['test']['x_test_range']
# generate data
train_dl, test_ds = sin_data.generate(
    n_train, x_range, gap, gap_frac, batch_size, seed, n_test, x_test_range
)
#-------------------- Generate Ackermann Data ---------------------------------------------------------------------------
# extract ackermann data parameters
n_train         = config['ackermann_data']['train']['n_train']
wheelbase       = config['ackermann_data']['train']['wheelbase']
steer_range     = config['ackermann_data']['train']['steer_range']
v_range         = config['ackermann_data']['train']['v_range']
area            = config['ackermann_data']['train']['area']
dt              = config['ackermann_data']['train']['dt']
pos_noise       = config['ackermann_data']['train']['pos_noise']
yaw_noise       = config['ackermann_data']['train']['yaw_noise']
batch_size      = config['ackermann_data']['train']['batch_size']
seed            = config['ackermann_data']['train']['seed']
n_test          = config['ackermann_data']['test']['n_test']
# generate data
ackermann_train_dl, ackermann_test_ds = ackermann_data.generate(
    n_train, n_test, batch_size, v_range, steer_range, wheelbase, dt, pos_noise, yaw_noise, area, seed
)
'''
#########################################################################################################################
# SINGLE PNN
#########################################################################################################################
print('\n-------------------- SINE PNN ----------------------------------------------------------------------------------')
# extract model parameters
nn_type             = 'single_pnn'
model_type          = 'pnn'
model_path          = config[nn_type]['model']['model_path']
input_dim           = config[nn_type]['model']['input_dim']
output_dim          = config[nn_type]['model']['output_dim']
hidden_dim          = config[nn_type]['model']['hidden_dim']
model_params        = [model_path, model_type, input_dim, output_dim, hidden_dim]
# extract training parameters
loss_fcn            = loss.nll
epochs              = config[nn_type]['train']['epochs']
learn_rate          = float(config[nn_type]['train']['learn_rate'])
training_params     = [loss_fcn, train_dl, epochs, learn_rate]
# load/train deterministic model
model, loss_data    = load_model(model_params, training_params)
# validate model
validate.single_pnn(model, train_dl, test_ds, loss_data)
plt.show()
'''

'''
#########################################################################################################################
# MC DROPOUT SINE WAVE
#########################################################################################################################
print('\n-------------------- SINE MC DROPOUT ---------------------------------------------------------------------------')
# extract model parameters
nn_type             = 'mc_dropout'
model_type          = 'dropout_pnn'
model_path          = config[nn_type]['model']['model_path']
input_dim           = config[nn_type]['model']['input_dim']
output_dim          = config[nn_type]['model']['output_dim']
hidden_dim          = config[nn_type]['model']['hidden_dim']
p                   = config[nn_type]['model']['p']
model_params        = [model_path, model_type, input_dim, output_dim, hidden_dim, p]
# extract training parameters
loss_fcn            = loss.nll
epochs              = config[nn_type]['train']['epochs']
learn_rate          = float(config[nn_type]['train']['learn_rate'])
training_params     = [loss_fcn, train_dl, epochs, learn_rate]
# extract evalutation parameters
T                   = config[nn_type]['eval']['T']
# load/train deterministic model
model, loss_data    = load_model(model_params, training_params)
# validate model
validate.mc_dropout(model, T, train_dl, test_ds, loss_data)
'''

#########################################################################################################################
# MC DROPOUT INVERSE ACKERMANN
#########################################################################################################################
print(f'-------------------- ACKERMANN MC DROPOUT -----------------------------------------------------------------------')
# extract model parameters
nn_type             = 'ackermann_mc_dropout'
model_type          = 'dropout_pnn'
model_path          = config[nn_type]['model']['model_path']
input_dim           = config[nn_type]['model']['input_dim']
output_dim          = config[nn_type]['model']['output_dim']
hidden_dim          = config[nn_type]['model']['hidden_dim']
p                   = config[nn_type]['model']['p']
model_params        = [model_path, model_type, input_dim, output_dim, hidden_dim, p]
# extract training parameters
loss_fcn            = loss.nll
epochs              = config[nn_type]['train']['epochs']
learn_rate          = float(config[nn_type]['train']['learn_rate'])
training_params     = [loss_fcn, ackermann_train_dl, epochs, learn_rate]
# extract evalutation parameters
T                   = config[nn_type]['eval']['T']
# load/train deterministic model
model, loss_data    = load_model(model_params, training_params)
# validate model
validate.ackermann_mc_dropout(model, T, wheelbase, dt, area, v_range, steer_range, pos_noise, yaw_noise, loss_data)

plt.show()