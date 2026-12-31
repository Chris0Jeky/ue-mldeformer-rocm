using UnrealBuildTool;

public class MLDTrainTarget : TargetRules
{
	public MLDTrainTarget(TargetInfo Target) : base(Target)
	{
		Type = TargetType.Game;
		DefaultBuildSettings = BuildSettingsVersion.Latest;
		IncludeOrderVersion = EngineIncludeOrderVersion.Latest;
		ExtraModuleNames.Add("MLDTrain");
	}
}
