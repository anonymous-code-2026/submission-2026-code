python train_rfqi.py --data_eps=0.3 --rho=0.5 --gendata_pol=sac --env=Hopper-v3 --max_trn_steps=500000 --eval_freq=1000 --eval_episodes=10 --device=cuda --batch_size=1000 --actor_lr=3e-4 --critic_lr=8e-4 --adam_eps=1e-6 --adam_lr=1e-3 --mixed=True

python eval_rfqi.py --env=Hopper-v3 --rho=0.5 --device=cuda --mixed=True --gendata_pol=sac --data_eps=0.3

python train_rfqi.py --data_eps=0.3 --rho=0.5 --gendata_pol=sac --env=Hopper-v3 --max_trn_steps=500000 --eval_freq=1000 --eval_episodes=10 --device=cuda --batch_size=1000 --actor_lr=3e-4 --critic_lr=8e-4 --adam_eps=1e-6 --adam_lr=1e-3 --mixed=True --policy_smooth_eps=0.05 --policy_smooth_reg=0.1 --q_smooth_eps=0.05 --q_smooth_reg=0.1 --q_smooth_tau=0.2 --num_smooth_samples=20 

python eval_rfqi.py --env=Hopper-v3 --rho=0.5 --device=cuda --mixed=True --gendata_pol=sac --data_eps=0.3 --comment=_policy_smooth_eps0.05_reg0.1_q_smooth_eps0.05_reg0.1_tau0.2_samples20

