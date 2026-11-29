param([Parameter(Mandatory=$true)][string]$Annual,[Parameter(Mandatory=$true)][string]$Image)
$ErrorActionPreference='Stop'
Add-Type -AssemblyName System.Windows.Forms.DataVisualization
Add-Type -AssemblyName System.Drawing
$c=New-Object System.Windows.Forms.DataVisualization.Charting.Chart
$c.Width=1160
$c.Height=500
$c.BackColor='White'
$a=$c.ChartAreas.Add('coverage')
$a.AxisX.MajorGrid.Enabled=$false
$a.AxisX.Interval=2
$a.AxisX.Minimum=1996
$a.AxisX.Maximum=2027
$a.AxisY.Minimum=0
$a.AxisY.Maximum=1
$a.AxisY.Interval=.2
$a.AxisY.LabelStyle.Format='0%'
$a.AxisY.MajorGrid.LineColor='Gainsboro'
$a.AxisY.Title='盈利股票占比'
$a.AxisY.TitleFont=New-Object System.Drawing.Font('Microsoft YaHei UI',10)
$s=$c.Series.Add('年度');$s.ChartType='Column';$s.Color=[Drawing.ColorTranslator]::FromHtml('#08766D')
foreach($row in (Import-Csv -LiteralPath $Annual | Sort-Object {[int]$_.year})){
 $i=$s.Points.AddXY([int]$row.year,[double]::Parse($row.positive_rate,[cultureinfo]::InvariantCulture))
 if([int]$row.year -eq 2026){$s.Points[$i].Color=[Drawing.ColorTranslator]::FromHtml('#996527')}
}
$line=New-Object System.Windows.Forms.DataVisualization.Charting.StripLine
$line.IntervalOffset=.5;$line.BorderWidth=1;$line.BorderColor='DimGray';$line.BorderDashStyle='Dash'
$a.AxisY.StripLines.Add($line)
$t=$c.Titles.Add('每年从现金开始，同一规则有多少只股票赚钱？')
$t.Font=New-Object System.Drawing.Font('Microsoft YaHei UI',17,[System.Drawing.FontStyle]::Bold)
$note=$c.Titles.Add('春节复市十日＋急跌反弹，各半资金独立交易同一只股票；2026 年截至 11 月 27 日。')
$note.Font=New-Object System.Drawing.Font('Microsoft YaHei UI',10)
$c.SaveImage($Image,'Png');$c.Dispose()
