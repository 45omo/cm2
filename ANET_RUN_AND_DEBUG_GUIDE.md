# CM2 跑通 ANet 与 VSCode 断点指南

这份文件按“刚接触 dense video captioning/caption 方向”的方式写：先跑通数据流，再看模型，再看 loss 和评估。你可以一边读一边在 VSCode 里打开对应文件打断点。

## 1. 已生成的 VSCode 调试入口

我已生成：

- `.vscode/launch.json`
- `CM2 Train ANet (debug)`
- `CM2 Eval ANet (debug)`

在 VSCode 左侧 “Run and Debug” 里选择 `CM2 Train ANet (debug)`，然后按 F5。这个配置等价于项目里的 `train_anet.sh`，但额外加了 `--debug`，保存目录会变成 debug 开头，方便你试跑。

注意：VSCode 的真实断点通常存放在用户本机的 VSCode workspace storage 里，不适合直接写入项目仓库。因此我没有在代码里插入会改变行为的 `breakpoint()`，而是给你精确断点清单。你在下方文件行号左侧单击即可。

## 2. 建议断点怎么打

### A. 参数与配置是否变成 ANet

1. `opts.py:464`
   - 位置：`if args.cfg_path:`
   - 看点：确认 `cfgs/anet_clip_cm2.yml` 被读入。

2. `opts.py:475`
   - 位置：`print("args.id: {}".format(args.id))`
   - 看点：在 Debug Console 里查看：
     - `args.cfg_path`
     - `args.target_domain`
     - `args.bank_type`
     - `args.train_caption_file`
     - `args.val_caption_file`
     - `args.visual_feature_folder`
     - `args.dict_file`
     - `args.vocab_size`

### B. 数据集读取与特征读取

3. `train.py:72`
   - 位置：创建 `train_dataset = PropSeqDataset(...)`
   - 看点：训练 annotation、feature、vocabulary 是否都是 `data/anet/...`。

4. `data/video_dataset.py:187`
   - 位置：`self.anno = json.load(open(anno_file, 'r'))`
   - 看点：`anno_file` 是否为 `data/anet/captiondata/train_modified.json` 或 `val_1.json`。

5. `data/video_dataset.py:206`
   - 位置：`self.viz_feats = torch.load(feature_folder[0])`
   - 看点：这里会加载 ANet clip 视觉特征。当前配置期望路径是 `data/anet/features/clipvitl14.pth`。

6. `data/video_dataset.py:274`
   - 位置：`key = str(self.keys[idx])`
   - 看点：第一个 video id 是什么，例如 `v_...`。

7. `data/video_dataset.py:277`
   - 位置：`feats = self.viz_feats[key].numpy()`
   - 看点：
     - `key in self.viz_feats`
     - `feats.shape`
     - 如果走到 except 并打印 zero padding，说明特征 pth 里没有这个 video id。

8. `data/video_dataset.py:281`
   - 位置：`duration = self.anno[key]['duration']`
   - 看点：
     - `duration`
     - `captions[:2]`
     - `gt_timestamps[:2]`

9. `data/video_dataset.py:294`
   - 位置：`caption_label = ...`
   - 看点：自然语言 caption 如何被词表转成 token id。

10. `data/video_dataset.py:303`
    - 位置：`return feats, gt_featstamps, ...`
    - 看点：单个样本最终返回了哪些东西。

11. `data/video_dataset.py:16`
    - 位置：`def collate_fn(batch):`
    - 看点：多个样本如何拼成 batch。

12. `data/video_dataset.py:149`
    - 位置：`return dt`
    - 看点：训练循环拿到的 `dt` 字典结构，重点看：
      - `dt['video_tensor'].shape`
      - `dt['video_length']`
      - `dt['gt_boxes'].shape`
      - `dt['cap_tensor'].shape`
      - `dt['video_key']`

### C. Memory Bank / 检索分支

13. `ret_utils.py:4`
    - 位置：`def load_clip_memory_bank(args):`
    - 看点：`args.bank_type` 是否是 `['anet']`。

14. `ret_utils.py:11`
    - 位置：读取 `anet_scene_sentences.npy`、`anet_clip_token_embeds.npy`、`anet_scene_videoID.npy`
    - 看点：代码默认从 `bank/anet/clip/` 读 memory bank，不是从 `data/anet/features/` 读。

15. `ret_utils.py:30`
    - 位置：`return pair_bank`
    - 看点：
      - `pair_bank['vid_sent_embeds'].shape`
      - `len(pair_bank['vid_sentences'])`

### D. 模型 forward 与 loss

16. `train.py:226`
    - 位置：`encoded_feature = model(...)`
    - 看点：仅当 `opt.save_mode=True` 才走这里，正常训练一般不走。

17. `train.py:230`
    - 位置：`output, loss = model(...)`
    - 看点：这是主 forward 入口。

18. `cm2/cm2_ret_encdec_clip.py:361`
    - 位置：`def forward(...)`
    - 看点：模型拿到的 `dt`、`memory_bank`、`eval_mode`。

19. `cm2/cm2_ret_encdec_clip.py:455`
    - 位置：`if eval_mode or self.opt.caption_loss_coef == 0:`
    - 看点：训练时通常会走 matched/full train 的哪个分支。

20. `cm2/cm2_ret_encdec_clip.py:560`
    - 位置：`loss, last_indices, aux_indices = criterion(...)`
    - 看点：DETR matching 后的 loss 字典。

21. `cm2/criterion.py:410`
    - 位置：`def forward(self, outputs, targets):`
    - 看点：`outputs['pred_logits']`、`outputs['pred_boxes']` 和 `targets` 怎么计算 loss。

22. `cm2/matcher.py:192`
    - 位置：`def forward(self, outputs, targets, verbose=False, return_C=False):`
    - 看点：匈牙利匹配的 cost 矩阵。

23. `train.py:232`
    - 位置：`final_loss = sum(...)`
    - 看点：最终参与反传的 loss 项。

24. `train.py:233`
    - 位置：`final_loss.backward()`
    - 看点：确认 loss 是正常数值，不是 nan。

## 3. 从 yc2 切换到 anet 要改哪些地方

项目已经提供 ANet 配置和脚本：

- `cfgs/anet_clip_cm2.yml`
- `train_anet.sh`
- `eval_anet.sh`

训练时核心是使用：

```bash
python train.py --text_crossAttn --ret_encoder avg --cfg_path cfgs/anet_clip_cm2.yml --exp_name Clip_anet_100k_20window_30ep --sim_attention cls_token --target_domain anet --bank_type anet --soft_k 100 --window_size 20
```

评估时核心是使用：

```bash
python eval.py --bank_type anet --text_crossAttn --text_crossAttn_loc after --sim_match window_cos --ret_text token --target_domain anet --down_proj deep --eval_folder anet_clip_cm2 --exp_name best --eval_transformer_input_type queries --able_ret --sim_attention cls_token
```

你真正需要检查的是这些位置：

1. `cfgs/anet_clip_cm2.yml`
   - `visual_feature_type: ['clip']`
   - `visual_feature_folder: ['data/anet/features/clipvitl14.pth']`
   - `train_caption_file: data/anet/captiondata/train_modified.json`
   - `val_caption_file` 建议显式加上 `data/anet/captiondata/val_1.json`
   - `gt_file_for_eval: ['data/anet/captiondata/val_1.json', 'data/anet/captiondata/val_2.json']`
   - `gt_file_for_para_eval: ...anet...`
   - `dict_file: data/anet/vocabulary_activitynet_thres2.json`
   - `vocab_size: 8517`
   - `feature_dim: 768`

2. 命令行参数
   - `--cfg_path cfgs/anet_clip_cm2.yml`
   - `--target_domain anet`
   - `--bank_type anet`
   - `--eval_folder anet_clip_cm2`

3. Memory bank 路径
   - 代码默认从 `bank/anet/clip/` 读取：
     - `anet_scene_sentences.npy`
     - `anet_clip_token_embeds.npy`
     - `anet_scene_videoID.npy`
   - 你截图里这些文件似乎放在了 `data/anet/features/` 下。若不改代码，应该把它们放到 `bank/anet/clip/`，或把 `--bank_path` 改成能让 `ret_utils.py` 拼出正确路径的位置。

4. 视觉特征路径
   - 当前配置读取 `data/anet/features/clipvitl14.pth`。
   - 你截图里是 `CLIP_train.pth` 和 `CLIP_val.pth`。这两者和代码当前读取逻辑不完全一致，因为 `PropSeqDataset` 只接收一个 `visual_feature_folder[0]`，训练集和验证集都会读同一个 pth。
   - 最省事的方式：准备或合并一个包含 train 和 val video id 的 `clipvitl14.pth`。
   - 如果你确定 `CLIP_train.pth` 已经包含训练和验证所有 key，也可以把配置改成 `data/anet/features/CLIP_train.pth`。
   - 如果 `CLIP_train.pth` 只有训练、`CLIP_val.pth` 只有验证，就需要改 `data/video_dataset.py`，让它根据 `is_training` 选择不同 pth；否则验证时会大量 zero padding。

## 4. 我已经修正的一处明显问题

`cfgs/anet_clip_cm2.yml` 原来有：

```yaml
gt_file_for_eval: ['data/anet/captiondata/val_1.json', 'ata/anet/captiondata/val_2.json']
```

第二个路径少了 `d`。我已修正为：

```yaml
gt_file_for_eval: ['data/anet/captiondata/val_1.json', 'data/anet/captiondata/val_2.json']
```

## 5. 给初学者的调试顺序

建议第一次不要直接盯模型结构，先看数据是否健康：

1. 先停在 `opts.py:475`，确认所有路径都是 ANet。
2. 再停在 `data/video_dataset.py:277`，确认 feature pth 能用当前 video id 取到特征。
3. 再停在 `data/video_dataset.py:149`，确认 batch 里的 tensor shape 正常。
4. 然后停在 `ret_utils.py:30`，确认 memory bank 数量和 shape 正常。
5. 最后停在 `train.py:230`、`train.py:232`、`train.py:233` 看 forward、loss、backward。

只要前四步健康，模型部分的错误就会少很多；如果前四步有一个错，后面通常只是连锁反应。
