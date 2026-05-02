python train_rfqi.py --data_eps=0.3 --env=CartPole-v0 --max_trn_steps=20000 --eval_freq=500 --device=cuda --data_size=1000000 --batch_size=100 --rho=0.5 --gendata_pol=ppo

python eval_rfqi.py --data_eps=0.3 --gendata_pol=ppo --env=CartPole-v0 --rho=0.5

python train_rfqi.py --data_eps=0.3 --env=CartPole-v0 --max_trn_steps=20000 --eval_freq=500 --device=cuda --data_size=1000000 --batch_size=100 --rho=0.5 --gendata_pol=ppo \
--policy_smooth_eps=0.05 --policy_smooth_reg=0.1 --q_smooth_eps=0.05 --q_smooth_reg=0.1 --q_smooth_tau=0.2 --num_smooth_samples=20 

python eval_rfqi.py --data_eps=0.3 --gendata_pol=ppo --env=CartPole-v0 --rho=0.5 --comment=_policy_smooth_eps0.05_reg0.1_q_smooth_eps0.05_reg0.1_tau0.2_samples20