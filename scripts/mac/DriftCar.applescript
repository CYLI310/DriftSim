-- DriftCar.app: double-click to drive the real car from this Mac, with no receiver on the car.
-- Asks which policy to drive and whether to keep learning, starts driftsim-live in the background and
-- opens its live view, whose Drive panel is the transmitter (hold Space = dead-man, W/A/S/D or a
-- gamepad). When it is already running, asks whether to open it or stop it (the car goes to neutral).
-- Built by make_app.sh, which stores the repository path in Contents/Resources/repo_path.
-- All the real work is done by scripts/driftcar-app.sh.

on run
	set launcher to my launcherPath()
	if launcher is "" then
		display dialog "DriftCar could not find its repository." & return & return & ¬
			"Rebuild the app with scripts/mac/make_app.sh in the DriftSim folder." buttons {"OK"} default button "OK" with title "DriftCar" with icon stop
		return
	end if

	set liveURL to ""
	try
		set liveURL to do shell script quoted form of launcher & " --status"
	end try

	if liveURL is not "" then
		set choice to button returned of (display dialog "DriftCar is running at " & liveURL & return & return & ¬
			"Stopping it puts the car in neutral and ends the run (its files are kept)." buttons {"Stop", "Cancel", "Open"} default button "Open" cancel button "Cancel" with title "DriftCar" with icon note)
		if choice is "Open" then
			open location liveURL
		else if choice is "Stop" then
			try
				do shell script quoted form of launcher & " --stop"
				display notification "The car is in neutral." with title "DriftCar"
			on error errMsg
				display dialog "Could not stop DriftCar:" & return & return & errMsg buttons {"OK"} default button "OK" with title "DriftCar" with icon caution
			end try
		end if
		return
	end if

	set models to paragraphs of (do shell script quoted form of launcher & " --models")
	if models is {} or models is {""} then
		display dialog "No trained policy found (rl_runs/<run> with best.pt, or live_runs/<time>)." & return & return & ¬
			"Train one in DriftSim first." buttons {"OK"} default button "OK" with title "DriftCar" with icon stop
		return
	end if
	set picked to choose from list models with title "DriftCar" with prompt "Which policy drives the car?" default items {item 1 of models}
	if picked is false then return
	set model to item 1 of picked

	set carChoice to button returned of (display dialog "Drive the real car (ESP-NOW bridge on USB, or the car's Wi-Fi), or practise on the emulator?" buttons {"Cancel", "Emulator", "Real car"} default button "Real car" cancel button "Cancel" with title "DriftCar")
	set carArg to "rc"
	if carChoice is "Emulator" then set carArg to "emu"

	set learnChoice to button returned of (display dialog "Keep learning while it drives (live RL), or only drive the policy?" buttons {"Cancel", "Drive only", "Learn"} default button "Learn" cancel button "Cancel" with title "DriftCar")
	set learnArg to "learn"
	if learnChoice is "Drive only" then set learnArg to "drive"

	display notification "Connecting to the car..." with title "DriftCar"
	try
		do shell script quoted form of launcher & " --start " & quoted form of model & " " & carArg & " " & learnArg
	on error errMsg
		display dialog "DriftCar could not start:" & return & return & errMsg buttons {"OK"} default button "OK" with title "DriftCar" with icon stop
	end try
end run

on launcherPath()
	try
		set repoFile to (POSIX path of (path to me)) & "Contents/Resources/repo_path"
		set repo to do shell script "cat " & quoted form of repoFile
		set launcher to repo & "/scripts/driftcar-app.sh"
		do shell script "test -x " & quoted form of launcher
		return launcher
	on error
		return ""
	end try
end launcherPath
