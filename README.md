# TFNC
def get_hparams_class(dataset_name):
    if dataset_name not in globals():
        raise NotImplementedError(
            "Dataset not found: {}".format(dataset_name)
        )
    return globals()[dataset_name]


class FD():
    def __init__(self):
        super(FD, self).__init__()

        self.train_params = {
            "num_epochs": 40,
            "batch_size": 32,
            "weight_decay": 1e-4,
            "step_size": 50,
            "lr_decay": 0.5,
        }

        self.alg_hparams = {
            "SHOT": {"pre_learning_rate": 1e-3, "learning_rate": 1e-5, "ent_loss_wt": 0.8467, "im": 0.2983, "target_cls_wt": 0},
            "AaD": {"pre_learning_rate": 1e-3, "learning_rate": 1e-5, "beta": 5, "alpha": 1},
            "NRC": {"pre_learning_rate": 1e-3, "learning_rate": 1e-5, "epsilon": 1e-5},
            "MAPU": {"pre_learning_rate": 1e-3, "learning_rate": 1e-5, "ent_loss_wt": 0.8467, "im": 0.2983, "TOV_wt": 0.169},
            "TemSR": {"pre_learning_rate": 1e-3, "learning_rate": 7e-6, "ent_loss_wt": 4.87809, "disc_loss_wt": 50, "src_like_entropy_wt": 3.45814, "Gent": False, "src_like_epochs": 3, "trg_disc_epochs": 3, "trg_max_min_loss_wt": 5.26417, "AR_hid_dim": 128, "num_splits": 8, "num_masked": 1, "anchor_percent": 0.3, "CL_temp": 0.05, "detach": False},
            "TFNC": {"pre_learning_rate": 1e-3, "learning_rate": 7e-6, "lambda_IM": 10, "lambda_nbr": 0.0625, "lambda_angular": 0.125},
        }


class EEG():
    def __init__(self):
        super(EEG, self).__init__()

        self.train_params = {
            "num_epochs": 40,
            "batch_size": 32,
            "weight_decay": 1e-4,
            "step_size": 50,
            "lr_decay": 0.5,
        }

        self.alg_hparams = {
            "SHOT": {"pre_learning_rate": 1e-3, "learning_rate": 1e-5, "ent_loss_wt": 0.4216, "im": 0.5514, "target_cls_wt": 0.0081},
            "AaD": {"pre_learning_rate": 1e-3, "learning_rate": 1e-5, "beta": 9, "alpha": 1},
            "NRC": {"pre_learning_rate": 1e-3, "learning_rate": 1e-5, "epsilon": 1e-5},
            "MAPU": {"pre_learning_rate": 1e-3, "learning_rate": 1e-5, "ent_loss_wt": 0.4216, "im": 0.5514, "TOV_wt": 0.6385},
            "TemSR": {"pre_learning_rate": 1e-3, "learning_rate": 5e-5, "ent_loss_wt": 1, "disc_loss_wt": 50, "src_like_entropy_wt": 1, "Gent": True, "src_like_epochs": 3, "trg_disc_epochs": 3, "trg_max_min_loss_wt": 2.09309, "AR_hid_dim": 64, "num_splits": 8, "num_masked": 1, "anchor_percent": 0.3, "CL_temp": 0.05, "detach": True},
            "TFNC": {"pre_learning_rate": 1e-3, "learning_rate": 1e-5, "lambda_IM": 1, "lambda_nbr": 0.0625, "lambda_angular": 0.125},
        }


class HAR():
    def __init__(self):
        super(HAR, self).__init__()

        self.train_params = {
            "num_epochs": 100,
            "batch_size": 32,
            "weight_decay": 1e-4,
            "step_size": 50,
            "lr_decay": 0.5,
        }

        self.alg_hparams = {
            "SHOT": {"pre_learning_rate": 1e-3, "learning_rate": 1e-4, "ent_loss_wt": 0.6709, "im": 0.8969, "target_cls_wt": 0.3312},
            "AaD": {"pre_learning_rate": 1e-3, "learning_rate": 1e-4, "beta": 10, "alpha": 1},
            "NRC": {"pre_learning_rate": 1e-3, "learning_rate": 1e-5, "epsilon": 1e-5},
            "MAPU": {"pre_learning_rate": 1e-3, "learning_rate": 1e-4, "ent_loss_wt": 0.05897, "im": 0.2759, "TOV_wt": 0.5},
            "TemSR": {"pre_learning_rate": 1e-3, "learning_rate": 5e-4, "ent_loss_wt": 0.1, "disc_loss_wt": 50, "src_like_entropy_wt": 1.5, "Gent": True, "src_like_epochs": 3, "trg_disc_epochs": 3, "trg_max_min_loss_wt": 3.64, "AR_hid_dim": 64, "num_splits": 8, "num_masked": 1, "anchor_percent": 0.3, "CL_temp": 0.01, "detach": True},
            "TFNC": {"pre_learning_rate": 1e-3, "learning_rate": 3e-3, "lambda_IM": 4, "lambda_nbr": 0.0625, "lambda_angular": 0.125},
        }


class WISDM():
    def __init__(self):
        super(WISDM, self).__init__()

        self.train_params = {
            "num_epochs": 40,
            "batch_size": 32,
            "weight_decay": 1e-4,
            "step_size": 50,
            "lr_decay": 0.5,
        }

        self.alg_hparams = {
            "SHOT": {},
            "AaD": {},
            "NRC": {},
            "MAPU": {"pre_learning_rate": 1e-3, "learning_rate": 1e-5, "ent_loss_wt": 0.4216, "im": 0.5514, "TOV_wt": 0.6385},
            "TemSR": {},
            "TFNC": {"pre_learning_rate": 1e-3, "learning_rate": 8e-5, "lambda_IM": 9, "lambda_nbr": 0.0625, "lambda_angular": 0.125},
        }


class HHAR():
    def __init__(self):
        super(HHAR, self).__init__()

        self.train_params = {
            "num_epochs": 40,
            "batch_size": 32,
            "weight_decay": 1e-4,
            "step_size": 50,
            "lr_decay": 0.5,
        }

        self.alg_hparams = {
            "SHOT": {},
            "AaD": {},
            "NRC": {},
            "MAPU": {"pre_learning_rate": 1e-3, "learning_rate": 1e-5, "ent_loss_wt": 0.8467, "im": 0.5514, "TOV_wt": 0.2983},
            "TemSR": {},
            "TFNC": {"pre_learning_rate": 1e-3, "learning_rate": 1e-4, "lambda_IM": 1, "lambda_nbr": 0.0625, "lambda_angular": 0.125},
        }


class EMG():
    def __init__(self):
        super(EMG, self).__init__()

        self.train_params = {
            "num_epochs": 40,
            "batch_size": 32,
            "weight_decay": 1e-4,
            "step_size": 50,
            "lr_decay": 0.5,
        }

        self.alg_hparams = {
            "SHOT": {},
            "AaD": {},
            "NRC": {},
            "MAPU": {},
            "TemSR": {},
            "TFNC": {"pre_learning_rate": 1e-3, "learning_rate": 1.05e-3, "lambda_IM": 8, "lambda_nbr": 0.0625, "lambda_angular": 0.125},
        }


class OPPORTUNITY():
    def __init__(self):
        super(OPPORTUNITY, self).__init__()

        self.train_params = {
            "num_epochs": 40,
            "batch_size": 32,
            "weight_decay": 1e-4,
            "step_size": 50,
            "lr_decay": 0.5,
        }

        self.alg_hparams = {
            "SHOT": {},
            "AaD": {},
            "NRC": {},
            "MAPU": {},
            "TemSR": {},
            "TFNC": {"pre_learning_rate": 1e-3, "learning_rate": 3e-3, "lambda_IM": 1, "lambda_nbr": 0.0625, "lambda_angular": 0.125},
        }
