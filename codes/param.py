from option import args
import data
import model
import utils
import loss
import trainer
import os
from ptflops import get_model_complexity_info

checkpoint = utils.checkpoint(args)

sr_model = model.Model(args, checkpoint)

flops, params = get_model_complexity_info(sr_model, (3,64,64),as_strings=True,print_per_layer_stat=True)
print('Flops:  ' + flops)
print('Params: ' + params)