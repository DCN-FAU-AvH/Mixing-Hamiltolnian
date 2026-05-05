import os
import time
import logging
import pytz


def create_tests_folder(parent_folder="", prefix="", postfix=""):
    # Create tests_folder based on time and change it to Berlin time zone
    time_stamp = int(time.time())
    time_zone = pytz.timezone("Europe/Berlin")
    test_time = pytz.datetime.datetime.fromtimestamp(time_stamp, time_zone)
    test_time = test_time.strftime("%Y%m%d-%H%M%S")
    tests_folder = os.getcwd() + f"/{parent_folder}/{prefix}{test_time}{postfix}"
    os.makedirs(tests_folder)
    print(f"\nWorking in folder {tests_folder}\n")
    return tests_folder

def logging_setup():
    # Create a logger
    logger = logging.getLogger('my_logger')
    logger.setLevel(logging.DEBUG)

    # Create a folder to save the results and 0_scenario.txt
    save_folder = create_tests_folder(parent_folder="results", prefix="")
    file_handler = logging.FileHandler(save_folder + "/0_scenario.txt")
    file_handler.setLevel(logging.DEBUG)
    logger.addHandler(file_handler)
    
    return logger, save_folder