python train_rfqi.py --data_eps=0.3 --rho=0.5 --gendata_pol=sac --env=Walker2d-v3 --max_trn_steps=500000 --eval_freq=1000 --eval_episodes=10 --device=cuda --batch_size=1000 --actor_lr=3e-4 --critic_lr=8e-4 --adam_eps=1e-6 --adam_lr=1e-3 --mixed=True

python eval_rfqi.py --env=Walker2d-v3 --rho=0.5 --device=cuda --mixed=True --gendata_pol=sac --data_eps=0.3

python train_rfqi.py --env=Walker2d-v3 --mixed=True --data_eps=0.3 --gendata_pol=sac --rho=0.5 --max_trn_steps=250000 --eval_freq=1000 --eval_episodes=10 --device=cuda --batch_size=1000 --actor_lr=3e-4 --critic_lr=8e-4 --adam_eps=1e-6 --adam_lr=1e-3 --policy_smooth_eps=0.07 --policy_smooth_reg=0.5 --q_smooth_eps=0.03 --q_smooth_reg=0.0001 --q_smooth_tau=0.2 --num_smooth_samples=20 

python train_rfqi.py --env=Walker2d-v3 --mixed=True --data_eps=0.3 --gendata_pol=sac --rho=0.5 --max_trn_steps=250000 --eval_freq=1000 --eval_episodes=10 --device=cuda --batch_size=1000 --actor_lr=3e-4 --critic_lr=8e-4 --adam_eps=1e-6 --adam_lr=1e-3 --policy_smooth_eps=0.05 --policy_smooth_reg=0.1 --q_smooth_eps=0.05 --q_smooth_reg=0.1 --q_smooth_tau=0.2 --num_smooth_samples=20 