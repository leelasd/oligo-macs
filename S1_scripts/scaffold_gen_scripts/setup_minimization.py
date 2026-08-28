import torch
torch.set_num_threads(1)
from aimnet import load_AIMNetSMD, load_AIMNetSMD_ens, AIMNetCalculator
from dftd4 import D4_model

if torch.cuda.is_available():
    model = load_AIMNetSMD_ens().cuda()
else:
    model = load_AIMNetSMD_ens()


try:
    calculator = D4_model(xc='wB97x', calc=AIMNetCalculator(model))
    #print('using D4_model')
except:
    print('error making D4_model, using vanila AIMNet model')
    calculator = AIMNetCalculator(model)

if __name__ == '__main__':
    print('import this in other scripts')
    quit()
