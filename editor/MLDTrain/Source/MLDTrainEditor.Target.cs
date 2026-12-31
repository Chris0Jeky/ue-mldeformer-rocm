using UnrealBuildTool;

public class MLDTrainEditorTarget : TargetRules
{
	public MLDTrainEditorTarget(TargetInfo Target) : base(Target)
	{
		Type = TargetType.Editor;
		DefaultBuildSettings = BuildSettingsVersion.Latest;
		IncludeOrderVersion = EngineIncludeOrderVersion.Latest;
		ExtraModuleNames.Add("MLDTrain");
	}
}
