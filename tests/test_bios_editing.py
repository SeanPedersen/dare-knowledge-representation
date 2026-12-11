"""Behavioral tests for factual profiles and persistent weight edits."""
import torch
from kr.lm import SequenceDREGAGPT, build_factual_lm_corpus
from kr.bios_editing import profiles_from_corpus, question_prefix, alternate_training_ids, answer_logits, edit_weight


def test_profiles_questions_and_entity_disjoint_holdout():
    corpus=build_factual_lm_corpus(num_known_people=16,num_unknown_people=4,seed=42)
    profiles=profiles_from_corpus(corpus)
    assert len(profiles)==16 and len({(p.first,p.last) for p in profiles})==16
    for i,p in enumerate(profiles):
        a=i%5; pos=int(corpus.val_qa_ans_pos[i])
        assert question_prefix(p,a,corpus.vocab,0)==corpus.val_qa_ids[i,:pos].tolist()
        assert p.values[a]==int(corpus.val_qa_ans_tok[i])
    data=alternate_training_ids(corpus,profiles,list(range(8)))
    assert data.shape[0]==8*5 and data.shape[1]==corpus.seq_len
    for row in data:
        names={(int(row[3]),int(row[4]))}
        assert not names & {(p.first,p.last) for p in profiles[8:]}


def test_edit_changes_only_one_weight_and_obeys_rank_and_norm():
    torch.manual_seed(4)
    corpus=build_factual_lm_corpus(num_known_people=16,num_unknown_people=4,seed=42)
    profiles=profiles_from_corpus(corpus)
    model=SequenceDREGAGPT(vocab_size=len(corpus.vocab),max_seq_len=corpus.seq_len,d_model=32,n_layer=1,n_head=4,num_slots=8,drega_layers=(),use_ebm=False).eval()
    prefix=question_prefix(profiles[0],0,corpus.vocab)
    with torch.no_grad():original_pred=int(answer_logits(model,[prefix],corpus.pad_id,torch.device('cpu')).argmax())
    new=(original_pred+1)%len(corpus.vocab)
    state={k:v.detach().clone() for k,v in model.state_dict().items()}
    parameter='blocks.0.mlp.2.weight'
    result=edit_weight(model,parameter,prefix,new,corpus.pad_id,torch.device('cpu'),max_norm=.3,step_size=.2,max_steps=3,rank_one=True)
    delta=model.state_dict()[parameter]-state[parameter]
    assert 0<result['weight_delta_norm']<=.30001
    singular=torch.linalg.svdvals(delta)
    assert singular[1:].norm()<1e-5*singular[0].clamp_min(1e-8)
    assert all(torch.equal(value,state[key]) for key,value in model.state_dict().items() if key!=parameter)
