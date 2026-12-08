# Portiloop software

This software works with the [Coral implementation](https://github.com/Portiloop/portiloop-hardware) of the `Portiloop` EEG closed-loop stimulation device.

It enables controlling the `Portiloop` from a Graphical User Interface (GUI).

## Tutorials

Step-by-step, interactive tutorials on running a closed-loop auditory stimulation night with the Portiloop V2.3 (equipment, electrodes, the Control Center, the night, the recording files) and on processing the recordings (with a real night as the example dataset) are in [`docs/`](docs/README.md) and published at <https://portiloop.github.io/portiloop-software/>. The analysis code they use is in [`examples/processing`](examples/processing/README.md).

## Quick links
- [Installation on the Portiloop](#installation-portiloop-v3)
- [GUI usage](#usage)
- [Developer guide](#developer-guide)

## Installation (Portiloop V2.3):

You have just got your hands on the hardware for the Portiloop V2.3 (a Google Coral Dev Board Mini and a Portiloop board). Here are the steps you need to follow to get started.

### Hadware prerequisites
- A power bank and a USB-C cable
- A male-to-female jupmer wire, and a Linux PC (required to reflash if you brick the Coral Dev Board Mini)
- Headphones with a jack that has TWO rings (not three) (required if you want to use the sound output)
- A micro-SD card (required if you want to record signal)


### Flashing the Google Coral
Find the instructions to update your Coral Dev Board Mini to the latest OS version [here](https://coral.ai/docs/dev-board-mini/reflash/).

_(We recommend the force-fastboot method, as it works without `mdt`)_

:warning: : The portiloop software will not work if you ignore this step.
The software is developed for version 5.0 Eagle (Dec 2020), downloadable [here](https://dl.google.com/coral/mendel/excelsior/excelsior-eagle-20201210233645.zip)

:warning: If at any point you brick your Portiloop (i.e., if the power light gets stuck on orange and never turns green), the only solution is to reflash the Coral with the force fastboot method, using a female-to-male jumper wire as described [here](https://gweb-coral-full.uc.r.appspot.com/docs/dev-board-mini/reflash/#force-boot-into-fastboot-mode). We also recommend that you wipe out the content of the home folder by executing `bash flash.sh -H` instead of executing `bash flash.sh` at the end of these instructions.

### Accessing the Google Coral

These first steps will help you set up an SSH connection to the device.

- Connect a USB-C cable to the OTG-port on the board and to your _Linux_ host machine. Then connect to the board through serial (or via `mdt`) by executing `screen /dev/ttyACM0` (or `mdt devices` then `mdt shell`)

_If you see a message telling you that screen is busy, you can use `sudo lsof /dev/ttyACM0` and then retry the screen step._

- Login to the board using the default username and password: mendel
- Once you are logged in, you can now connect to your desired wifi network using `nmtui`.
- Enable SSH access with password by executing the following command:

`sudo sed -i 's/PasswordAuthentication no/PasswordAuthentication yes/g' /etc/ssh/sshd_config`

_(if you get an error message, you can instead execute `sudo nano /etc/ssh/sshd_config`, find the `PasswordAuthentication no` line, replace 'no' by 'yes', and save by pressing `CTRL + o`, then `ENTER`, then `CTRL + x`)_

- Note your randomly-generated hostname (displayed as `mendel@your-hostname`) or define a custom hostname (`sudo hostnamectl set-hostname <your hostname here>`)
- Shutdown the device (`sudo shutdown now` or press the `Power` button for 3 seconds) and pull out the OTG-port cable before the Coral board reboots (which otherwise happens automatically after a few seconds as long as this cable is plugged in).

Next time you turn the Coral board on, you should be able to ssh into it using the hostname (or the IP address of the device):
- `ssh mendel@your-hostname.local`

If some issues arise, make sure your PC is connected to the same network as the Coral Dev Board Mini.

### Software installation

- Plug the `USB-C Power` cable in and turn the portiloop on by pressing the `Power` button for 3 seconds.
- SSH into the device
- Clone this repository in the home folder: `cd ~ && git clone https://github.com/Portiloop/portiloop-software.git`
- Go into the cloned repository: `cd ~/portiloop-software`,
- Run `make` and follow the instructions when prompted. Reboot when complete.
- :information_source: `make` usually fails just before the last step (when attempting to play a test sound). Whenever it does, just call `make` again.
- :information_source: The first time you reboot after completing `make`, the device may fail to shutdown. In that situation, just wait for a few seconds after pressing the power button and unplug the power cable.

That's it! Your Jupyter server should now be up and running, listening on IP address `192.168.4.1` and port `8080`, and automatically starting whenever the system boots up. You can now access it by typing `192.168.4.1:8080` in your browser. This should lead you to a login page where you'll be prompted for your password. If any issue arises, try with a different web browser.
Similarly, the `Simple UI` can be accessed by typing `192.168.4.1:8081` in your browser. 

#### Updating from older versions:

  ```
  cd ~/portiloop-software/portiloop/setup_files
  sudo cp miniforge_jupyter.service /etc/systemd/system/jupyter.service
  sudo cp simplegui.service /etc/systemd/system/simplegui.service
  sudo cp limits.conf /etc/security/limits.d/portiloop.conf
  sudo systemctl daemon-reload && sudo systemctl restart jupyter.service simplegui.service
  ```

## Usage:

### SD card

To work on the Portiloop, your SD card must have a partition. You can check whether your SD card has a partition by accessing the Coral via SSH, and executing `lsblk`. This command should output something like:
```
NAME         MAJ:MIN RM  SIZE RO TYPE MOUNTPOINT
mmcblk0      179:0    0  7.3G  0 disk 
├─mmcblk0p1  179:1    0    4M  0 part 
├─mmcblk0p2  179:2    0  128M  0 part /boot
├─mmcblk0p3  179:3    0    2G  0 part /home
└─mmcblk0p4  179:4    0  5.2G  0 part /
mmcblk0boot0 179:32   0    4M  1 disk 
mmcblk0boot1 179:64   0    4M  1 disk 
mmcblk2      179:96   0  119G  0 disk 
└─mmcblk2p1  179:97   0  119G  0 part
```
i.e., the SD card should appear as `mmcblk2` and have a partition appearing as `mmcblk2p1`.

When using an SD card to record your EEG signal in CSV format, plug the SD card into your `Portiloop`, either before powering the `Portiloop` on or at any time afterwards: it is mounted under `/media/sd_card` when it is inserted (`/etc/udev/rules.d/99-portiloop-sd-card.rules`, installed by `make`).
The software checks for the SD card at the start of each recording (and the Simple GUI's `SD Card` box is updated when the page is opened, when a tab is selected and every 5 seconds).
Your CSV will then be recorded in the SD card under the `workspace` folder.
On a Portiloop installed before, add the rule with `sudo cp ~/portiloop-software/portiloop/setup_files/sd_card.rules /etc/udev/rules.d/99-portiloop-sd-card.rules && sudo udevadm control --reload`.
Remove the SD card only when no recording is running.
Otherwise, your CSV will be recorded in internal memory under `/home/mendel/workspace`

_:warning: Recording large CSV files in internal memory will quickly make your `Portiloop` unusable: the internal memory is quite small and recording CSVs in internal memory should never be done, except for quick testing.
In case you inadvertently fill up your `Portiloop` internal memory, it will refuse to boot and you will have to reflash and reinstall the entire system._

### Signal recording file

When recording signal, the structure of the output CSV file depends on the number of channels of your Portiloop, on whether detection / stimulation is enabled, and on your specific Detector / Stimulator.

:information_source: _the `stimulation_on` column is `1` while detection is running and `0` while it is paused (during the "Stimulation starts after" delay, and while the detection electrode, the reference or the bias is off), in both conditions; the `stimulation` column contains the stimulus that has been sent (Cond B) or that would have been sent (Cond A, sham)._

The CSV file comes with JSON files of the same name:
- `_metadata.json`: the settings of the recording. With the Simple GUI, `impedances_kohm` and `impedance_check_time` contain the last impedance check of the `Check` tab (`"?"` if no check was performed, `"<1"` for an electrode below 1 kΩ, which is within the accuracy of the measurement). The electrodes that were `"OFF"` at that check (except the detection channel) are `"disabled"` in `channel_states`: their channel is powered down and records `0`.
- `_stats.json`: the sampling statistics of the recording. `lost_samples` lists the CSV rows (`0` for the first sample) that repeat the previous sample because a conversion was missed (the capture process was late), and `nb_lost_samples` their number.
- `_leadoff.json`: the lead-off events of the recording. Electrodes without contact are removed from the bias loop (at the start of the recording, or when they fall off during the night) so that they do not degrade the other channels. While the detection electrode is off, or while the reference or bias electrode seems off, detection and stimulation are paused (`stimulation_on` is `0`). See `portiloop/src/core/leadoff.py` for details.


### Headphones

To use headphones on the `Portiloop`, plug the headphones in before powering the device.
Then, when you turn the device on, it should play a sound in the headphones when the light turns green.

### Power up

To power the `Portiloop`, plug your USB-C battery into `USB-C Power` and press the `Power` button for 3 seconds.
Then, wait for the light next to `USB-C Power` to turn green (the green color indicates that boot was successful).

### Power down

To power the `Portiloop` down, press the `Power` button for 3 seconds again and wait for a couple more seconds for the light close to `USB-C Power` to turn off.
You can then unplug the `USB-C Power` cable.

When everything goes smoothly, the light close to `USB-C Power` turns off.
However, it may happen that this light refuses to turn off due to some internal issue.
In that case, just wait for a couple more seconds before unplugging.

### Indicator LEDs

The Portiloop system has 3 indicator LEDs:
- Coral board LED between the two USB-C connectors:
  - orange: boot in progress
  - green: boot complete
  - red: the Coral Dev Board Mini is in fastboot mode, ready to flash
  - turned off when the Portiloop is off
- Portiloop power LED
  - (disabled by default, can be enabled programatically)
- Portiloop indicator LED
  - (disabled by default, can be enabled programatically)

### Connect

Connect your computer (or smartphone) to the WiFi access point of the `Portiloop` that you want to use.

The `Portiloop` has two web-based Graphical User Interfaces that you can access via any web browser:
- A user-friendly `Simple UI`
  - _accessible via `192.168.4.1:8081`_
- An advanced UI in the form of a `jupyter` notebook
  - _accessible via `192.168.4.1:8080`_

### Simple UI
To access the `Simple UI`, open your favorite browser and enter the following address: `192.168.4.1:8081`.

This UI is pretty self-explanatory.
It has several options, including:
- Detecting patterns of interest in real-time (e.g., Sleep Spindles)
- Performing closed-loop stimulation based on this detection
- Recording raw EEG along with the above detections in a CSV file

You can select the relevant pipeline and parameters for your experiments in the `Advanced` tab.

:information_source: The `Acquisition only` pipeline does not perform any detection or stimulation.

#### Sleep staging (TinySleepNet) and Sleep staging (NanoSleepNet)
These pipelines stage the sleep every 30 s (W, N1, N2, N3, REM) from the Fpz - Cz derivation, without stimulation. They differ only in the model: TinySleepNet (1.5 M parameters, TensorFlow Lite) or NanoSleepNet-TCN (17 k parameters, NumPy; each epoch is staged from it and the 9 epochs before it).
- Set the `Detection channel` to the Cz electrode and the `Fpz channel` to the Fpz electrode (both referenced to the same electrode). The defaults, 6 and 8, match the CLAS protocol montage.
- The sampling frequency must be 250 Hz; otherwise, or if the Fpz or Cz channel is disabled, or if the model cannot be used, the recording goes on without staging: the GUI shows a warning at the start and `<recording>_staging.json` gives the reason.
- The stage of the last completed 30 s epoch is written to the `detection` column of the recording (0: none yet, 1: W, 2: N1, 3: N2, 4: N3, 5: REM), and each epoch to `<recording>_stages.tsv` next to it (`first_row`: row of the recording where the epoch starts).
- The staging starts at once: the `Stimulation starts after` setting does not apply (there is no stimulation). It restarts from scratch after the detection is paused; it stops for the rest of the recording if the Fpz or Cz electrode is off.
- The models (`portiloop/models/tinysleepnet`, `portiloop/models/nanosleepnet`) were trained and evaluated on the Sleep-EDF dataset; they have not been validated on Portiloop recordings.

### Jupyter UI

The `Portiloop` advanced UI is a web-based interface running as a `jupyter` server.
To access this UI, open your favorite browser and enter the following address: `192.168.4.1:8080`.

You should now be connected to the `jupyter` server.

_If the jupyter notebook is not yet created:_
- Hit `New` and select `Python 3`.

This creates a `jupyter` notebook, in which you can simply paste and execute the following:

```python
from portiloop.capture import JupyterUI

cap = JupyterUI()
```

#### Channels:

The `Channels` panel enables you to configure each electrode:
- `simple`: the electrode is used to measure signal
- `bias`: the electrode is used to output the measured bias ("ground") signal
- `test`: the electrode is used to output a test signal
- `temp`: the electrode is used to output a signal corresponding to the ADS temperature (conversion required)

#### General controls:

- `Freq` is the desired sampling rate
- `Time` is the maximum duration of the experiment (you can also stop the experiment manually)
- `Recording` is the name of the `.csv` output file if you wish to record the signal locally
- Tick `Filter` to enable the online filtering pipeline
- Tick `Detect` to enable the online detection pipeline
- Tick `Stimulate` to enable the online stimulation pipeline
- Tick `Record CSV` to record the signal in the file designated in `Recording`
- Tick `Stream LSL` to broadcast the signal on the local network via [LSL](https://labstreaminglayer.readthedocs.io/info/intro.html)
- Tick `Display` to display the signal in the GUI
- `Threshold` enables customizing the optional detection threshold from the GUI (e.g., for classifiers)
- The `Clock` widget lets you select the sampling method:
  - `Coral` sets the `ADS1299` sampling rate to twice your target sampling rate, and uses the Coral Real-Time clock to stick to your target sampling rate
  - `ADS` sets the `ADS1299` sampling rate to the closest compatible to your target sampling rate and uses the ADS interrupts

#### Custom Filtering

The `Filtering` section lets you customize the filtering pipeline from the GUI.

- The `FIR filter` switch lets you select between the default low-pass FIR filter (used in the Portiloop [paper](https://arxiv.org/abs/2107.13473)), or customize this filter according to your needs (`FIR order` and `FIR cutoff`)
- `Polyak mean`, `Polyak std` and `Epsilon` let you customize the online standardization pipeline, which also acts as a high-pass filter (only available in the `Sleep Spindles` pipeline)


## Developer guide:

The core Portiloop software architecture is defined in `portiloop.src.core`.
It defines the three interfaces that developers of custom pipelines must implement:
- `processing.py` defines the `Processor` interface, in charge of all signal processing.
- `detection.py` defines the `Detector` interface, in charge of all detection algorithms/models.
  A `Detector` may also define `skip(n_points)`: the capture loop then calls it for the points it does not pass to `detect` (detection paused, electrode off);
  and `channels`, the list of channels it uses (default: the detection channel): the detection is paused when one of their electrodes is off.
- `stimulation.py` defines the `Stimulator` interface, in charge of all response to the detector output.

The Portiloop software is a Python library.
You may implement the aforementioned interfaces, and put your subclasses in a `pipeline` dictionary.
The `portiloop.custom.custom_pipelines` module defines the `PIPELINES` dictionary, which you can modify to define your custom Portiloop pipeline: just add an entry following the existing template, i.e.:

```python
from portiloop.src.custom.custom_pipelines import PIPELINES

PIPELINES["Your_Pipeline_Name"] = { # This name will appear in the Portiloop GUIs.
    "processor": Your_Processor_Class, # class of your Processor implementation (not instance).
    "detector": Your_Detector_Class, # class of your Detector implementation (not instance).
    "stimulator": Your_Stimulator_Class, # class of your Stimulator implementation (not instance).
    "config_modifiers": {}
},
```
You can then feed this dictionary as argument to the Portiloop GUIs. For instance:
```python
# Define a custom pipeline:

from portiloop.src.core.processing import Processor
from portiloop.src.core.detection import Detector
from portiloop.src.core.stimulation import Stimulator


class MyProcessor(Processor):
    def __init__(self, config_dict, lsl_streamer=None, csv_recorder=None):
        super().__init__(config_dict, lsl_streamer, csv_recorder)

    def filter(self, value):
        return value


class MyDetector(Detector):
    def __init__(self, config_dict, lsl_streamer=None, csv_recorder=None):
        super().__init__(config_dict, lsl_streamer, csv_recorder)

    def detect(self, datapoints):
        return None


class MyStimulator(Stimulator):
    def __init__(self, config_dict, lsl_streamer=None, csv_recorder=None):
        super().__init__(config_dict, lsl_streamer, csv_recorder)

    def stimulate(self, detection_signal):
        pass

    def test_stimulus(self):
        pass


if __name__ == "__main__":

    # Launch the user-side Portiloop GUI with this custom pipeline:

    from portiloop.src.simple_gui.simple_gui import SimpleUI
    from portiloop.src.custom.custom_pipelines import PIPELINES

    PIPELINES["My pipeline name"] = {
        "processor": MyProcessor,
        "detector": MyDetector,
        "stimulator": MyStimulator,
        "config_modifiers": {}
    },

    gui = SimpleUI(pipelines=PIPELINES)
    gui.run(port=8082)
```
_Note: ports `8080` and `8081` are used by the default GUIs that were set up when you executed `make`. To disable these default GUIs and free the corresponding ports, disable the corresponding systemctl services._

## Contribute:

Developers of new Portiloop pipelines that are to be merged with the repo must work entirely under the `portiloop.custom` package, where abstract interfaces are implemented for tasks such as Sleep Spindle or Sleep Slow Oscillations detection and stimulation.
Abide only to these interfaces and do not make additional assumptions, otherwise your custom pipeline will break the Portiloop GUIs, which rely exclusively on these interfaces.

:warning: Non-core internal developers should not modify the `portiloop.core` package, nor the `jupyter_gui` and `simple_gui` packages.
If you feel you need to do any of these things, please ask for assistance, as you are probably doing something wrong.
## License

This project is released under the [MIT License](LICENSE).
