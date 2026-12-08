"""Study-specific eligibility filters and outcome definitions."""

from datetime import datetime as dt
import numpy as np

def inclusion_list(data,selection,criteria):
    """Retain rows whose criterion is in the supplied selection."""
    data = data[data[criteria].isin(selection)]
    return data

def is_different(data,selection,criteria):
    """Retain rows whose criterion differs from the supplied value."""
    data = data[data[criteria] != selection]
    return data

def lower_than(data,selection,criteria):
    """Retain rows at or below the supplied threshold."""
    data = data[data[criteria] <= selection]
    return data

def greater_than(data,selection,criteria):
    """Retain rows at or above the supplied threshold."""
    data = data[data[criteria] >= selection]
    return data

# dictionary to connect exclusion criteria to operation 
operations = {
   'therapy':inclusion_list,
     'RTx_finished':is_different,
     'CTx_finished':is_different,
     'days_img_to_rtx':lower_than,
     'days_rtx_to_op':lower_than,
     'SliceThickness':lower_than,
     'histology':inclusion_list,
     'cM':is_different,
     'Plane':inclusion_list,
     'Dose': greater_than,
     'cT': greater_than    
}

# apply operation
def operate(data,selection,criteria):
    """Apply the configured eligibility operation for a criterion."""
    if criteria in operations:
        return operations[criteria](data,selection,criteria)
    else:
        return f"Unknown operation: {criteria}"

def response_TRG(data,data_select,outcome):
    """Define a binary response endpoint using the configured TRG threshold."""
    IDs = data[['SSID','TRG'] + data_select['clinical_data']]
    IDs = IDs.dropna()
    IDs.loc[:,outcome] = 0
    
    class_sep = data_select['outcomes'][outcome]
    IDs.loc[IDs['TRG'] >= class_sep, outcome] = 1

    return IDs

def response_ypTypN(data,data_select,outcome):
    """Define response using the configured pathological stage thresholds."""
    ypTypN = ['ypT','ypN']
    class_params = data_select['outcomes'][outcome]
    IDs = data[['SSID'] + data_select['clinical_data'] + ypTypN[0:len(class_params)]]
    IDs = IDs.dropna()
    IDs.loc[:,outcome] = 1


    for i,class_sep in enumerate(class_params):
        print (class_sep)
        IDs.loc[IDs[ypTypN[i]] > class_sep,outcome] = 0

    
    return IDs
        
def response_downstaging(data,data_select,outcome):
    """Define response from T and/or N downstaging."""
    class_params = data_select['outcomes'][outcome]
    IDs =  data[['SSID','cT','cN','ypT','ypN'] + data_select['clinical_data']]
    IDs = IDs.dropna()
    IDs.loc[:,outcome] = 0

    if 'T' in class_params:
        IDs.loc[IDs['cT'] > IDs['ypT'],outcome] = 1

    if 'N' in class_params:
        IDs.loc[IDs['cN'] > IDs['ypN'],outcome] = 1

    return IDs


def lymph_node_mets(data,data_select,outcome):
    """Assign the binary endpoint based on pathological nodal involvement."""
    IDs = data[['SSID','ypN'] + data_select['clinical_data']]
    IDs = IDs.dropna()
    IDs.loc[:,outcome] = 1
    
    IDs.loc[IDs['ypN'] >= 1, outcome] = 0    

    return IDs

def multiple_TRG(data,data_select,outcome):
    """Define a named binary TRG endpoint."""
    outcome_select = data_select['outcomes'][outcome]
    param = outcome_select.get('outcome_param')
    sep = outcome_select.get('separator')

    IDs = data[['SSID','TRG'] + data_select['clinical_data']]
    IDs = IDs.dropna()
    IDs.loc[:,param] = 0
    IDs.loc[IDs['TRG'] >= sep, param] = 1

    return IDs  

def survival_analysis(data,data_select,outcome):
    # disease-free survival
    # select the reference time point from yaml file
    """Construct event indicators, follow-up times and configured time-specific endpoints using the original event loop."""
    outcome_select = data_select['outcomes'][outcome]

    ref_tp = outcome_select.get('ref_tp')
    # shortest period of survival that a patient is considered for evaluation, default 0
    min_time = outcome_select.get('min_time')
    event_name = 'event_' + outcome_select.get('event_name')
    identifier = outcome_select.get('event_name')
    events = outcome_select.get('events')
    times = outcome_select.get('times')
    survial_times = outcome_select.get('survival_classifier')
    exclude_no_events = outcome_select.get('exclude_no_events') 

    # last_fu is always needed but can also be in times when event = OS. Avoid copying last_fu twice into the new dataframe
    if 'last_fu' in times: 
        IDs = data[['SSID'] + events + times + [ref_tp] + data_select['clinical_data']]
    else:
        IDs = data[['SSID','last_fu'] + events + times + [ref_tp] + data_select['clinical_data']]

    IDs = IDs.dropna(subset=events + [ref_tp] + data_select['clinical_data'])

    IDs[event_name] = 0
    IDs['event_time'] = 1000000 # really long. not reachable

    # event is set to 1 if any of the listed events is 1
    for event in events:
        IDs.loc[IDs[event] == 1, event_name] = 1


    for i in IDs.index:
        for event,time in zip(events,times):
            if IDs.loc[i,event] == 1:
                # calculate  survival time "%d.%m.%Y", "%Y-%m-%d"
                date1 = dt.strptime(IDs.loc[i,time], "%d.%m.%Y")
                date2 = dt.strptime(IDs.loc[i,ref_tp], "%d.%m.%Y")

                time = (date1 - date2).days
                # if several events happened, pick the shortest time
                if time < IDs.loc[i,'event_time']:
                    IDs.loc[i,'event_time'] = time
            else:
                # calculate censored survival time based on last follow up
                date1 = dt.strptime(IDs.loc[i,'last_fu'], "%d.%m.%Y")
                date2 = dt.strptime(IDs.loc[i,ref_tp], "%d.%m.%Y")

                IDs.loc[i,'event_time'] = (date1 - date2).days

    # exclude patients below min time
    IDs = IDs[IDs['event_time'] >= min_time ]

    # 
    if survial_times:

        for years in survial_times:
            time = years * 365
            class_string = str(years) + '_yrs_' + identifier
            IDs[class_string] = 0
            IDs.loc[IDs[event_name] == 1  , class_string] = 1
            IDs.loc[IDs[event_name] == 0  , class_string] = np.nan
            IDs.loc[IDs['event_time'] >= time , class_string] = 0

    IDs = IDs.drop(columns= events + times + ['last_fu',ref_tp])

    if exclude_no_events:
        include = (IDs[event_name] == 1) + (IDs['event_time'] >= exclude_no_events)
        IDs = IDs[include]


    
    return IDs



    return IDs

outcome_settings = {
    'response_TRG':response_TRG,
    'response_ypTypN': response_ypTypN,
    'response_downstaging':response_downstaging,
    'LNM': lymph_node_mets,
    'multiple_TRG': multiple_TRG,
    'survival_analysis': survival_analysis
}

def define_outcome(data,selection,outcome):
    """Dispatch to the configured endpoint definition."""
    if isinstance(outcome,list): #in survival analysis outcome is a list of two parameters
        return outcome_settings[outcome[1]](data,selection,outcome[0])
    else:
        return outcome_settings[outcome](data,selection,outcome) # for response
