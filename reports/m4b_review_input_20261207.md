# M4-B / BSR-T2 / same-forward NCKD proposal review

Analysis only. Do not change code, train, access server, or touch environments.

## Author proposal and claims

1. M4-B: retain independent MiT-B2 RGB/T encoders, no in-encoder FRM writeback. Remove M4-A's Proj_R/T and shared D_sep256. Use independent raw-pyramid MLP256 D_R/D_T on channels64/128/320/512. Claim this fixes Thermal48.94(val) to52.5–53.5 and locks RGB59.7(val); independent Thermal52.07 cited without verified protocol. Estimate mean(59.7+53)=56.35, beating CMX+B1 55.40.
2. Replace regional gated fusion with original CMX four parallel FFM modules applied to raw R/T pyramid features, no feedback to encoders, plus MLP512 fusion decoder. Claim Clean57.24(test) recovers to58.5. P-Clean training only, all three task heads, CE_F+lambdaR*CE_R+lambdaT*CE_T; .5/.5 or .5/.8. Claim9 BN layers see onlyClean, no mixed-BN drift; heads see100% samples rather than B1's allegedly10%; missing inference skips dead encoder/FFM/F decoder and is55% faster.
3. BSR-T2: initialize trained BSR-T1, unfreeze everything, fine-tune200–300epochs on50%clean25%R-only25%T-only or B1. BaseLR0.2x, adapters+heads1x claimed sufficient to retain Clean61val/58.3test. Called a perfect scientific contrast of in-encoderFRM+Comp versus noFRM+parallelFFM, with cheapest cost.
4. M4-B+OM-ST: detach fused logits as teacher, distill pureNCKD to both single logits in the same clean forward; claim zeroextraforward,1.0xtime,zeroaddedparameters,no hallucinated nightPerson because GT logit gradient0.

## Primary code and verified measurements

- Existing code: rgbt/rgf_cmx.py, rgbt/b1_official.py, rgbt/augment.py, train_baseline.py; vendor/cmx/models/net_utils.py (FeatureFusionModule/ChannelEmbed/CrossPath), vendor/cmx/models/decoders/MLPDecoder.py. BSR code exists in commit99c5e26, accessible read-only via git show; current branch RGF-CMX contains uncommitted B1 changes, preserve them.
- Verified server JSON snapshots: reports/rgf_pclean_val_test_epoch225_verified_20261207.json. Both val/test point to outputs/rgf_cmx_pclean_fp32_tf32_seed12345_400ep_v1/best.pth, epoch225; run.json confirms400ep,ImageNet init,TF32true,no strong_augment. Val392(day205/night187), test393(day205/night188).
- Overall RGF val Clean60.8910,R59.7090,T48.9441,mean54.3265. Test Clean57.2379,R53.7406,T50.5875,mean52.1640. Test R-T gap only3.1531.
- R-only actual class IoU day val->test: bump60.94->0.04, color_cone77.46->32.03, car_stop57.46->34.06; car89.78->89.32, person66.20->69.05, bike55.21->71.20. Day bump GT pixels315399->22782; test21 correct pixels,22748 predictedbackground. Overall guardrail38.02->9.08; night39.77->11.53; day has no GTguardrail in either split.
- BSR-T1 full val Clean61.2331,R53.3617,T46.9638,mean50.1627; test58.5585,49.0936,49.9629,49.5283. Frozen F retains originalbaseClean exactly; TF32false,500ep trainedCleanbase then400ep heads/adapters. Best epochnot given.
- CMX+B1 referenced55.4004 was previously user-reported secondval group, attributed by command order only; user challenged provenance. Do not treat it as independently verified until primary run identity confirmed.
- Current M4-A/RGF P-Clean already runs both independent encoders once and outputs fused/R/T for100% training samples. RGF+B1 now gives available heads CE on Clean+Degraded+their availableMissing: each modality present90% in expectation, not10%. Fusion excludes missing. RGF has noBN anywhere; inference already skips missing encoder/fusion. Budget400,TF32on. Both decoder/projector and fusion gradients act on encoders.
- Independent raw MLP256 heads still contain four linear projections C_s->256. FFM ChannelEmbed has2norms each; fusionMLP1norm. Independent heads defaultBN would add2 more unless GN selected.
- 1/3 dataset was created without source writes: train261,val131,test131,seed12345,D/Nstratification. Pilot A/B must both train on same subset; development should use subsetval, not optimize against test.
- Prior NCKD review/derivative: excluding GT gives dKL/dz_y=0 but no no-hallucination guarantee. DKD paper https://arxiv.org/html/2203.08679v2 ; originalimplementation https://github.com/megvii-research/mdistiller/blob/master/mdistiller/distillers/DKD.py . No new inference parameters needed, but KL/gating/backward still cost time.

Give a rigorous actionable review: feasibility, invalid causal/performance guarantees, fair ablation and prioritized minimal plan. Assess same-forward distillation applicability to existing M4-A as well as M4-B, training-mode teacher vs previous eval-clean mentor, BSR-T2 compute/initialization confounds. No speculative machinery or unnecessary audits. Distinguish measured facts from hypotheses and keep same-family assurance provisional.
