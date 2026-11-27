import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

from src.base.engine import BaseEngine
from src.utils.metrics import compute_all_metrics, masked_mape, masked_rmse



class ReFEREngine(BaseEngine):
    """
    ReFER training engine.
    """
    def __init__(self, cl_step, warm_step, horizon, incident=False,
                 lambda_delta=0.0, lambda_normal=0.0, lambda_desc=0.0, lambda_eir_mag=0.0, **args):
        # Safety: if auxiliary-loss weights are accidentally included in **args,
        # remove them before passing args to BaseEngine.
        if 'lambda_delta' in args:
            lambda_delta = args.pop('lambda_delta')
        if 'lambda_normal' in args:
            lambda_normal = args.pop('lambda_normal')
        if 'lambda_desc' in args:
            lambda_desc = args.pop('lambda_desc')
        if 'lambda_eir_mag' in args:
            lambda_eir_mag = args.pop('lambda_eir_mag')

        super(ReFEREngine, self).__init__(**args)

        self._cl_step = cl_step
        self._warm_step = warm_step
        self._horizon = horizon
        self._cl_len = 0
        self._incident = incident
        self._lambda_delta = float(lambda_delta)
        self._lambda_normal = float(lambda_normal)
        self._lambda_desc = float(lambda_desc)
        self._lambda_eir_mag = float(lambda_eir_mag)



    def _as_float_tensor(self, value):
        return torch.as_tensor(value, dtype=torch.float32, device=self._device)

    def _as_tensor(self, value):
        return torch.as_tensor(value, device=self._device)

    def _prepare_batch(self, batch):
        if isinstance(batch, dict):
            X = self._as_float_tensor(batch['x_data'])
            label = self._as_float_tensor(batch['y_data'])

            incident_data = None
            if self._incident:
                incident_data = {
                    'incident': self._as_float_tensor(batch['incident_features']),
                    'position': self._as_tensor(batch['incident_position']),
                    'distances': self._as_float_tensor(batch['incident_distances']),
                }

            sensor_data = None
            if 'sensor_data' in batch:
                sensor_data = {
                    key: self._as_tensor(value)
                    for key, value in batch['sensor_data'].items()
                }

            return X, label, incident_data, sensor_data

        X, label = batch
        X = self._as_float_tensor(X)
        label = self._as_float_tensor(label)
        return X, label, None, None

    def _predict(self, X, label, incident_data, sensor_data):
        if incident_data is not None:
            return self.model(
                X,
                label,
                incident_data=incident_data,
                sensor_data=sensor_data,
            )
        return self.model(X, label)

    def _unpack_model_output(self, output):
        """
        Support both the original tensor output and ReFER's auxiliary dict output.

        Tensor output:
            prediction tensor

        Dict output:
            {
                'prediction': y_pred,
                'normal': y_normal,
                'delta': delta_incident
            }
        """
        if isinstance(output, dict):
            if 'prediction' not in output:
                raise KeyError("Model output dict must contain key 'prediction'.")
            return output['prediction'], output
        return output, None

    def _get_lambda_delta(self):
        """
        Read lambda_delta from the engine first. If main.py did not pass it to the
        engine but did pass it to the model_args, fall back to model.model_args.
        """
        lambda_delta = float(getattr(self, '_lambda_delta', 0.0))
        if lambda_delta <= 0 and hasattr(self.model, 'model_args'):
            lambda_delta = float(self.model.model_args.get('lambda_delta', 0.0))
        return lambda_delta

    def _get_lambda_desc(self):
        lambda_desc = float(getattr(self, '_lambda_desc', 0.0))
        if lambda_desc <= 0 and hasattr(self.model, 'model_args'):
            lambda_desc = float(self.model.model_args.get('lambda_desc', 0.0))
        return lambda_desc

    def _get_lambda_eir_mag(self):
        lambda_eir = float(getattr(self, '_lambda_eir_mag', 0.0))
        if lambda_eir <= 0 and hasattr(self.model, 'model_args'):
            lambda_eir = float(self.model.model_args.get('lambda_eir_mag', 0.0))
        return lambda_eir

    def _get_lambda_normal(self):
        """Read lambda_normal from the engine or model args."""
        lambda_normal = float(getattr(self, '_lambda_normal', 0.0))
        if lambda_normal <= 0 and hasattr(self.model, 'model_args'):
            lambda_normal = float(self.model.model_args.get('lambda_normal', 0.0))
        return lambda_normal

    def _masked_plain_mae(self, preds, labels, valid_mask):
        """
        Plain MAE under a boolean valid mask.

        This is used for DeltaLoss in normalized space:
            Delta_target = Y_true_norm - stopgrad(Y_normal_norm)

        preds/labels: [B, H, N, 1]
        valid_mask:   [B, H, N, 1]
        """
        valid_mask = valid_mask.to(preds.device).bool()
        if valid_mask.sum() == 0:
            return torch.tensor(0.0, device=preds.device)

        return torch.mean(torch.abs(preds[valid_mask] - labels[valid_mask]))

    def _mask_value(self, label):
        mask_value = torch.tensor(0.0, device=label.device)
        if label.min() < 1:
            mask_value = label.min()
        return mask_value

    def _update_curriculum_length(self):
        self._iter_cnt += 1
        if self._iter_cnt < self._warm_step:
            self._cl_len = self._horizon
        elif self._iter_cnt == self._warm_step:
            self._cl_len = 1
        elif self._cl_step > 0:
            if (self._iter_cnt - self._warm_step) % self._cl_step == 0 and self._cl_len < self._horizon:
                self._cl_len += 1

    def train_batch(self):
        self.model.train()

        train_loss = []
        train_mape = []
        train_rmse = []
        self._dataloader['train_loader'].shuffle()

        iterator = self._dataloader['train_loader'].get_iterator()
        total_batches = self._dataloader['train_loader'].num_batch
        progress_bar = tqdm(
            iterator,
            total=total_batches,
            desc='Training',
            unit='batch',
            leave=False,
            position=0,
            dynamic_ncols=True,
            colour='green',
        )

        lambda_delta = self._get_lambda_delta()
        lambda_normal = self._get_lambda_normal()
        lambda_desc = self._get_lambda_desc()
        lambda_eir_mag = self._get_lambda_eir_mag()

        try:
            for batch in progress_bar:
                self._optimizer.zero_grad()

                X, label, incident_data, sensor_data = self._prepare_batch(batch)

                # Keep normalized label for DeltaLoss.
                # Model outputs are in normalized space before inverse_transform.
                label_norm = label

                model_output = self._predict(X, label, incident_data, sensor_data)
                pred_norm, aux_output = self._unpack_model_output(model_output)

                # The primary prediction loss follows the ReFER pipeline:
                # inverse-transform prediction and label, then compute masked MAE.
                pred, label_inv = self._inverse_transform([pred_norm, label])

                mask_value = self._mask_value(label_inv)
                if self._iter_cnt == 0:
                    print('check mask value', mask_value)

                self._update_curriculum_length()

                pred = pred[:, :self._cl_len, :, :]
                label_inv = label_inv[:, :self._cl_len, :, :]

                loss_pred = self._loss_fn(pred, label_inv, mask_value)
                loss = loss_pred

                # Optional reference anchoring for ReFER:
                #   L_normal = MAE(inverse(Y_normal), inverse(Y_true))
                # This prevents decomposition collapse where Y_normal is poor
                # and the residual branch compensates for it.
                if aux_output is not None and lambda_normal > 0:
                    if 'normal' not in aux_output:
                        raise KeyError("Model output must contain key 'normal' when lambda_normal > 0.")
                    y_normal_norm = aux_output['normal']
                    y_normal_inv, label_normal_inv = self._inverse_transform([y_normal_norm, label_norm])
                    y_normal_inv = y_normal_inv[:, :self._cl_len, :, :]
                    label_normal_inv = label_normal_inv[:, :self._cl_len, :, :]
                    loss_normal = self._loss_fn(y_normal_inv, label_normal_inv, mask_value)
                    loss = loss + lambda_normal * loss_normal
                else:
                    loss_normal = torch.tensor(0.0, device=self._device)

                # Optional residual supervision for ReFER:
                #   Delta_target = Y_true_norm - stopgrad(Y_normal_norm)
                #   L_delta = MAE(Delta_pred, Delta_target)
                #
                # DeltaLoss is computed in normalized space to avoid incorrect
                # inverse scaling of residuals.
                if aux_output is not None and lambda_delta > 0:
                    if 'normal' not in aux_output or 'delta' not in aux_output:
                        raise KeyError(
                            "ReFER auxiliary output must contain keys 'normal' and 'delta' "
                            "when lambda_delta > 0."
                        )

                    y_normal = aux_output['normal'][:, :self._cl_len, :, :]
                    delta_pred = aux_output['delta'][:, :self._cl_len, :, :]
                    label_norm_cl = label_norm[:, :self._cl_len, :, :]

                    delta_target = label_norm_cl - y_normal.detach()

                    # Use valid mask from original-scale labels, matching ReFER's masking.
                    valid_mask = label_inv != mask_value
                    loss_delta = self._masked_plain_mae(delta_pred, delta_target, valid_mask)

                    loss = loss + lambda_delta * loss_delta
                else:
                    loss_delta = torch.tensor(0.0, device=self._device)

                # Optional descriptor supervision for DPM:
                #   d_hat_q = query-side predicted drop-recovery descriptor
                #   d_q^*   = descriptor of true response residual Y - Y_ref
                # Both descriptors are standardized with the memory descriptor stats.
                if aux_output is not None and lambda_desc > 0:
                    pred_desc = aux_output.get('pred_response_desc', None)
                    target_desc = aux_output.get('target_response_desc', None)
                    if pred_desc is None or target_desc is None:
                        raise KeyError(
                            "lambda_desc > 0 requires aux_output['pred_response_desc'] and "
                            "aux_output['target_response_desc']. Enable --case_predict_response_desc."
                        )
                    loss_desc = F.smooth_l1_loss(pred_desc.float(), target_desc.detach().float())
                    loss = loss + lambda_desc * loss_desc
                else:
                    loss_desc = torch.tensor(0.0, device=self._device)

                # Optional ReFER event-response supervision:
                #   predict the expected episodic innovation magnitude per horizon.
                # Target is mean_abs(Y_true - Y_base) in normalized model space.
                if aux_output is not None and lambda_eir_mag > 0:
                    pred_mag = aux_output.get('pred_eir_mag', None)
                    target_mag = aux_output.get('target_eir_mag', None)
                    if pred_mag is None or target_mag is None:
                        raise KeyError(
                            "lambda_eir_mag > 0 requires aux_output['pred_eir_mag'] and "
                            "aux_output['target_eir_mag']. Enable --eir_predict_magnitude."
                        )
                    pred_mag = pred_mag[:, :self._cl_len]
                    target_mag = target_mag[:, :self._cl_len]
                    loss_eir_mag = F.smooth_l1_loss(pred_mag.float(), target_mag.detach().float())
                    loss = loss + lambda_eir_mag * loss_eir_mag
                else:
                    loss_eir_mag = torch.tensor(0.0, device=self._device)

                mape = masked_mape(pred, label_inv, mask_value).item()
                rmse = masked_rmse(pred, label_inv, mask_value).item()

                # Lightweight diagnostics for response-based models. This is
                # especially useful for checking whether y_normal is loaded,
                # whether delta_param explodes, and whether the gate saturates.
                if aux_output is not None and self._iter_cnt % 200 == 0:
                    debug_items = []
                    for name in ['normal', 'delta', 'delta_param', 'delta_mem', 'gate', 'prediction', 'pred_response_desc', 'target_response_desc', 'pred_eir_mag', 'target_eir_mag']:
                        value = aux_output.get(name, None)
                        if value is None:
                            continue
                        with torch.no_grad():
                            t = value.detach()
                            debug_items.append(
                                f"{name}: mean={t.mean().item():.4f}, std={t.std().item():.4f}, "
                                f"min={t.min().item():.4f}, max={t.max().item():.4f}"
                            )
                    if len(debug_items) > 0:
                        self._logger.info('[debug tensors] ' + ' | '.join(debug_items))

                loss.backward()
                if self._clip_grad_value != 0:
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), self._clip_grad_value)
                self._optimizer.step()

                train_loss.append(loss.item())
                train_mape.append(mape)
                train_rmse.append(rmse)

                if lambda_delta > 0 or lambda_normal > 0 or lambda_desc > 0:
                    progress_bar.set_postfix({
                        'loss': f'{loss.item():.4f}',
                        'pred': f'{loss_pred.item():.4f}',
                        'normal': f'{loss_normal.item():.4f}',
                        'delta': f'{loss_delta.item():.4f}',
                        'desc': f'{loss_desc.item():.4f}',
                        'mape': f'{mape:.4f}',
                        'rmse': f'{rmse:.4f}',
                    })
                else:
                    progress_bar.set_postfix({
                        'loss': f'{loss.item():.4f}',
                        'mape': f'{mape:.4f}',
                        'rmse': f'{rmse:.4f}',
                    })
        finally:
            progress_bar.close()

        return np.mean(train_loss), np.mean(train_mape), np.mean(train_rmse)

    def evaluate(self, mode):
        if mode == 'test':
            import os
            load_ckpt_path = os.environ.get('LOAD_CKPT_PATH', '').strip()
            if load_ckpt_path:
                msg = f"[LOAD_CKPT_PATH] loading checkpoint from {load_ckpt_path}"
                print(msg)
                self._logger.info(msg)
                self.load_model(load_ckpt_path)
            else:
                self.load_model(self._save_path)
        self.model.eval()

        preds = []
        labels = []
        with torch.no_grad():
            for batch in self._dataloader[mode + '_loader'].get_iterator():
                X, label, incident_data, sensor_data = self._prepare_batch(batch)
                model_output = self._predict(X, label, incident_data, sensor_data)
                pred, _ = self._unpack_model_output(model_output)
                pred, label = self._inverse_transform([pred, label])

                preds.append(pred.squeeze(-1).cpu())
                labels.append(label.squeeze(-1).cpu())

        preds = torch.cat(preds, dim=0)
        labels = torch.cat(labels, dim=0)

        # Optional prediction dump for incident-specific evaluation.
        # This is activated only when SAVE_PRED_PATH is set.
        # pred/true are already inverse-transformed because each batch is appended
        # after self._inverse_transform(...).
        if mode == 'test':
            import os
            save_pred_path = os.environ.get('SAVE_PRED_PATH', '').strip()
            if save_pred_path:
                out_dir = os.path.dirname(save_pred_path)
                if out_dir:
                    os.makedirs(out_dir, exist_ok=True)

                pred_np = preds.detach().cpu().numpy()
                true_np = labels.detach().cpu().numpy()

                np.savez_compressed(
                    save_pred_path,
                    pred=pred_np,
                    true=true_np,
                )

                msg = (
                    f"[SAVE_PRED_PATH] saved {save_pred_path}; "
                    f"pred shape={pred_np.shape}; true shape={true_np.shape}; "
                    f"pred range=({float(np.nanmin(pred_np)):.4f}, {float(np.nanmax(pred_np)):.4f}); "
                    f"true range=({float(np.nanmin(true_np)):.4f}, {float(np.nanmax(true_np)):.4f})"
                )
                print(msg)
                self._logger.info(msg)

        mask_value = torch.tensor(0.0)
        if labels.min() < 1:
            mask_value = labels.min()

        if mode == 'val':
            mae = self._loss_fn(preds, labels, mask_value).item()
            mape = masked_mape(preds, labels, mask_value).item()
            rmse = masked_rmse(preds, labels, mask_value).item()
            return mae, mape, rmse

        if mode == 'test':
            test_mae = []
            test_mape = []
            test_rmse = []
            print('Check mask value', mask_value)
            for i in range(self.model.horizon):
                res = compute_all_metrics(preds[:, i, :], labels[:, i, :], mask_value)
                log = 'Horizon {:d}, Test MAE: {:.4f}, Test RMSE: {:.4f}, Test MAPE: {:.4f}'
                self._logger.info(log.format(i + 1, res[0], res[2], res[1]))
                test_mae.append(res[0])
                test_mape.append(res[1])
                test_rmse.append(res[2])

            #log = 'Average Test MAE: {:.4f}, Test RMSE: {:.4f}, Test MAPE: {:.4f}'
            #self._logger.info(log.format(np.mean(test_mae), np.mean(test_rmse), np.mean(test_mape)))

            avg_mae = float(np.mean(test_mae))
            avg_rmse = float(np.mean(test_rmse))
            avg_mape = float(np.mean(test_mape))

            log = 'Average Test MAE: {:.4f}, Test RMSE: {:.4f}, Test MAPE: {:.4f}'
            self._logger.info(log.format(avg_mae, avg_rmse, avg_mape))

            result = {
                'mae': avg_mae,
                'rmse': avg_rmse,
                'mape': avg_mape,
                'horizon_mae': [float(x) for x in test_mae],
                'horizon_rmse': [float(x) for x in test_rmse],
                'horizon_mape': [float(x) for x in test_mape],
            }
            self.last_test_metrics = result
            return result
