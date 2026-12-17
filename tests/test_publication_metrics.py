from rac_harness.publication_metrics import publication_metrics


def test_passive_contact_and_wait_breakdown_keep_paper_denominators():
    rows=[dict(robot_pose=[0,0,32,0,0,0],sim_time_s=i*.1,
               nearby_agents=[dict(id='ped',type='human',pose=[x,0,32])])
          for i,x in enumerate((140,120,90,70,65))]
    result=publication_metrics(dict(task_completed=True,ped_count=1,HCR_event_count=1,
                                    raw_DCR=.8,SPL=.5,RC=1.),rows,
                               [{'hold_reason':'no_plan','guard_state':'PASS'},
                                {'primitive':'turn','guard_state':'RESELECT'}])
    assert result['SR'] and result['SafeSR'] and result['RAC-SR@80']
    assert not result['Strict-SafeSR'] and result['Ped.']==1
    assert result['Wait']==1 and result['wait_breakdown']=={'Plan':.5,'Yield':0,'Look':.5,'Recov.':0}
    assert result['guard']=={'PASS':1,'RESELECT':1}


def test_active_contact_and_paper_report_values():
    import json
    from rac_harness.metrics import report_values
    steps = [dict(robot_pose=[x,0,32,0,0,0], sim_time_s=i*.1,
                  nearby_agents=[dict(id='ped',type='human',pose=[140,0,32])])
             for i,x in enumerate((0,20,50,70))]
    row = dict(task_completed=True,ped_count=1,HCR_event_count=1,raw_DCR=.9,SPL=.5,RC=1.)
    scores = publication_metrics(row, steps)
    assert scores['active_contacts'] == 1
    assert scores['SR'] and not scores['SafeSR'] and not scores['Strict-SafeSR']
    assert not scores['RAC-SR@80'] and scores['Ped.'] == 1
    for payload in (scores, json.dumps(scores)):
        display = report_values(dict(SR=False, publication_metrics=payload, Latency=.1))
        assert display['SR'] and not display['Strict-SafeSR'] and display['Latency'] == .1
    assert report_values(dict(SR=False))['SR'] is None


def test_passive_contact_renders_separate_success_columns(tmp_path):
    from rac_harness import metrics, report
    import json
    import csv
    scores = {'SR': True, 'SafeSR': True, 'Strict-SafeSR': False, 'RAC-SR@80': True,
              'Ped.': 1, 'active_contacts': 0, 'stationary_contacts': 1, 'rear_contacts': 0,
              'contact_onsets_match': True}
    summary = dict(method='example', completed=1, expected=1, metric_contract_version=metrics.VERSION,
                   overall=dict(valid_n=1, SR=0, publication_metrics=scores))
    (tmp_path/'eval_summary.json').write_text(json.dumps(summary))
    row = dict(map='Map', episode_id='a', episode_index=0, episode_dir='a', task_type='pointgoal',
               steps=20, difficulty='dynamic_moderate', status='success', ped_count=1, SR=False,
               publication_metrics=json.dumps(scores))
    with (tmp_path/'results.csv').open('w', newline='') as out:
        writer = csv.DictWriter(out, fieldnames=list(row))
        writer.writeheader()
        writer.writerow(row)
    page = report.build(tmp_path).read_text()
    assert 'SR<b>1.000' in page and 'SafeSR<b>1.000' in page and 'Strict-SafeSR<b>0.000' in page
    assert '<td>success</td><td>1.000</td><td>1.000</td><td>0.000</td>' in page
    assert '0 active / 1 passive contacts' in page
