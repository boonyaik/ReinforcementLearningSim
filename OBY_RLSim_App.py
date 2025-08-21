from OBY_RLSim import OBY_RLSim

game = OBY_RLSim("oby_rlsim_config.dat", starting_balance=50)
choice = "C"
bal, res = game.pull(choice)
if res:
    print(f"Lever {res['lever']} | Cost={res['cost']} "
            f"Reward={res['reward']} | Net={res['net_gain']} | Balance={res['balance']}")
else:
    print(f"Skipped {choice}: insufficient funds")
