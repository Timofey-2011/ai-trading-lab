from unittest.mock import patch

import numpy as np
import pandas as pd

from scripts.audit_nonfinancial_mexico_robustness_replication import (
    YEARS, TARGET, SENSORS, coverage_audit, parse_workbook, year_origin,
)


def test_workbook_hours_and_missing_codes():
    frame=pd.DataFrame({'FECHA':pd.to_datetime(['2024-01-01','2024-01-01','2024-01-02']),
                        'HORA':[1,24,1],'ABC':[5,-99,7],'XYZ':[1,2,3]})
    with patch('scripts.audit_nonfinancial_mexico_robustness_replication.pd.read_excel',return_value=frame):
        result,counts=parse_workbook(b'unused')
    first=year_origin(2024)
    assert result.index.tolist()==[first,first+23*3600,first+24*3600]
    assert np.isnan(result.iloc[1]['ABC'])
    assert counts['duplicate_clock_rows']==0


def test_station_selection_never_depends_on_test_coverage():
    matrices={year:{field:pd.DataFrame({'AAA':[1.,2.,3.,4.],'BBB':[np.nan]*4}) for field in (TARGET,*SENSORS)} for year in YEARS}
    matrices[2025][TARGET]['AAA']=np.nan
    matrices[2025][TARGET]['BBB']=1.
    stations,_,summary=coverage_audit(matrices)
    assert stations==['AAA']
    assert summary['2025']['mean_target_coverage']==0
