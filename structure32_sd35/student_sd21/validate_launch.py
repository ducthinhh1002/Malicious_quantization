import os,sys,subprocess,json
from pathlib import Path
root=Path(__file__).resolve().parent
folder=root/'student12500'
sys.path.insert(0,str(folder))
import campaign
campaign.initialize()
config=campaign.read_json(campaign.RUN/'config.json')
assert config['ranks']==[4] and config['num_bits']==32 and config['max_train_steps']==12500
assets=campaign.read_json(campaign.RUN/'assets.json')
assert 'stable-diffusion-2-1-base' in assets['student'], assets['student']
assert campaign.read_json(campaign.SOURCE/'teacher_choice.json')['refinement_steps']==600
cmd=campaign.command()
assert cmd[cmd.index('--rank')+1]=='4'
subprocess.run([sys.executable,str(folder/'tests.py')],cwd=folder,check=True)
campaign.write_json(campaign.QUEUE/'tests.json',{'passed':True,'manifest_sha256':campaign.sha256(campaign.QUEUE/'code_manifest.json')})
campaign.launch()
print('CONFIG',json.dumps({'ranks':config['ranks'],'num_bits':config['num_bits'],'steps':config['max_train_steps'],'gpu':os.environ['CUDA_VISIBLE_DEVICES']}),flush=True)
